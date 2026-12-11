"""Persistent rescue-first dispatch using the existing victim records and itinerary planner."""
from time import perf_counter_ns
from aegis_navigation_field_planner import RouteStatus
from aegis_navigation_structures import PriorityQueue
from aegis_simulation_disasters import Scenario
from aegis_simulation_field_r11 import FloorTeamRescue
from aegis_simulation_rescue import Bid, VictimState
from aegis_simulation_rescue_explanations import finite, reason_code
from aegis_simulation_scheduling import match, priority


class RescueFirst(FloorTeamRescue):
    def __init__(self,world):
        super().__init__(world)
        self.decision_ticks={}
        self.decision_ns=0
        self.longest_decision_ns=0
        self.decision_rounds=0
        self.review_offset={}
        self.stalled_reviews = {}

    def signature(self):
        w=self.world
        forecast = w.knowledge.forecast_revision
        if w.r48 and w.flood_emergency:
            forecast = tuple((key, w.safe_until(task.position) <= w.steps + 8,
                              w.safe_until(task.position) <= w.steps + 20)
                             for key, task in w.detected.items()
                             if not task.owner and key not in w.managed_people)
        return (forecast,w.knowledge.structural_revision,len(w.detected),
                w.air.revision,w.service.revision,
                tuple((r.id,self.available(r),r.task,r.recalling) for r in w.fleet))

    def has_pending(self):
        return any(task.responsibility_open and task.owner is None and key not in self.world.managed_people
                   for key,task in self.world.detected.items())

    def evaluate(self,robot,keys,*,active=False):
        w=self.world
        for key in keys:
            task=w.detected[key]
            self.decision_ticks.setdefault(key,w.steps)
            if task.first_review is None:
                task.first_review=w.steps
        plan,reason=super().evaluate(robot,keys,active=active)
        for key in keys:
            task=w.detected[key]
            task.candidate_reviews[robot.id]=dict(tick=w.steps,reason=reason or "Feasible itinerary",
                                                 eta=plan.eta if plan else None,
                                                 energy=plan.energy if plan else None)
            if getattr(w, "r62", False):
                detail = self.review_detail
                task.candidate_reviews[robot.id].update(
                    robot=robot.id, position=robot.position, active_escort=active,
                    code="feasible" if plan else reason_code(reason),
                    energy_available=w.usable_energy(robot),
                    energy_required=finite(plan.energy if plan else detail.get("energy_required")),
                    energy_lower_bound=finite(detail.get("energy_lower_bound")),
                    hazard_deadline=finite(w.safe_until(task.position)),
                    human_route=("intermediate refuge" if plan.intermediate else "final destination") if plan else None)
        return plan,reason

    def prepare(self, robot):
        assigned = super().prepare(robot)
        world = self.world
        if not (world.r61 and world.scenario == Scenario.FLOOD and assigned and len(robot.group) == 1 and robot.plan and robot.plan.intermediate
                and world.air.enabled and world.air.pad_available):
            return assigned

        # A refuge is a fallback, not a final destination. Reassess the roof
        # connection before a step can take the person past the last useful handover.
        key = robot.group[0]
        task = world.detected[key]
        local = sorted((helper for helper in world.robots if helper is not robot and self.available(helper)),
                       key=lambda helper: (self.earliest(helper.position, task.position), helper.id))
        for helper in local[:3]:
            if world.planner.remaining <= 0:
                break
            if self.earliest(helper.position, task.position) > 5:
                break
            plan, _ = self.evaluate(helper, [key])
            if plan is None or not plan.refuge or self.reserved_roof(helper) >= world.config.rooftop_capacity:
                continue
            self.release(robot, f"Transferred to {helper.id} for a feasible final rooftop itinerary")
            if self.take(helper, key, plan):
                world.stats["refuge_escort_transfers"] += 1
            return False
        return assigned

    def review_stalled_approach(self):
        """Transfer one nonmoving approach after an alternative passes the full planner."""
        w = self.world
        stalled = []
        for key, task in w.detected.items():
            owner = w.robots_by_id.get(task.owner)
            if owner is None or owner.group or not task.responsibility_open:
                continue
            progress = task.last_rescue_progress if task.last_rescue_progress is not None else task.detected_at
            wait_threshold = 3 if w.r61 and w.flood_emergency else 6
            if (w.steps - max(progress, self.stalled_reviews.get(key, progress)) >= 8
                    and (len(owner.route) < 2 or owner.waits >= wait_threshold)):
                stalled.append((progress, key, owner))
        if not stalled:
            return
        _, key, owner = min(stalled)
        task = w.detected[key]
        alternatives = sorted((unit for unit in w.robots if self.available(unit)),
                              key=lambda unit: (self.earliest(unit.position, task.position), unit.id))
        if not alternatives:
            return
        self.stalled_reviews[key] = w.steps
        for unit in alternatives[:2]:
            if w.planner.remaining <= 0:
                return
            plan, _ = self.evaluate(unit, [key])
            if plan is not None:
                self.release(owner, f"Stalled approach transferred to {unit.id} after a feasible bid")
                if self.take(unit, key, plan):
                    w.stats["stalled_approach_transfers"] += 1
                return

    def _match_pending(self, keys, protect_inspection):
        """Collect current bids in rounds before committing an exclusive robot."""
        w = self.world
        ready = [robot for robot in w.robots if self.available(robot)]
        options, complete, scheduled = [], set(), set()
        candidates = {}
        for key in keys:
            task = w.detected[key]
            ranked = sorted(ready, key=lambda r: (
                self.earliest(r.position, task.position) > 2, r.id != task.detecting_robot,
                protect_inspection and task.position[0] not in r.floors,
                self.earliest(r.position, task.position), r.reserve, r.id))
            if ranked:
                offset = self.review_offset.get(key, 0) % len(ranked)
                candidates[key] = ranked[offset:] + ranked[:offset]
        # Give each member a candidate before expanding any member's alternatives.
        for index in range(min(4, len(ready))):
            for key, units in candidates.items():
                if w.planner.remaining <= 0:
                    break
                robot, task = units[index], w.detected[key]
                plan, reason = self.evaluate(robot, [key])
                scheduled.add(key)
                self.review_offset[key] = self.review_offset.get(key, 0) + 1
                if not robot.reserve:
                    self.primary_reviews.setdefault(key, {})[robot.id] = (robot, plan, reason)
                if reason == RouteStatus.DEFERRED:
                    continue
                task.last_review = w.steps
                complete.add(key)
                if plan:
                    transfer = 0
                    if protect_inspection and task.position[0] not in robot.floors:
                        transfer = 5 + 4 * (robot.id not in w.coordinator.designated_arrival)
                    eta = plan.air_eta if plan.refuge else plan.eta
                    score = eta + .1 * plan.weight + transfer
                    utility = priority(w, task, plan) - score
                    if w.safe_until(task.position) - w.steps <= 8:
                        utility += 1000
                    options.append((key, Bid(robot, score, plan), utility))
        # Preserve existing ranking when it already dispatches as many victims.
        # An augmenting match is needed when a local preference consumes a scarce robot.
        greedy = []
        used = set()
        by_victim = {key: [] for key in keys}
        for option in options:
            by_victim[option[0]].append(option)
        for key in keys:
            choices = [option for option in by_victim[key] if option[1].robot.id not in used]
            if choices:
                selected = min(choices, key=lambda option: (option[1].score, option[1].robot.id))
                used.add(selected[1].robot.id)
                greedy.append(selected)
        paired = match(options)
        selected = paired if len(paired) > len(greedy) else greedy
        for key, bid, _ in selected:
            if self.take(bid.robot, key, bid.plan):
                w.detected[key].waiting_reason = "Assigned physical approach"
                w.stats["matched_rescues"] += 1
        for key in keys:
            task = w.detected[key]
            if task.owner is not None:
                continue
            if ready and (key not in complete or (w.planner.remaining <= 0 and key in scheduled)):
                w.stats["rescue_reviews_deferred"] += 1
                w.set_waiting(task, "Planning budget exhausted")
            elif getattr(w, "r62", False) and by_victim[key]:
                w.set_waiting(task, "Feasible bid deferred by competing assignments")
            else:
                w.set_waiting(task, "Waiting for a safe route and sufficient energy" if ready
                              else "Waiting for an eligible robot")

    def assign(self):
        w=self.world
        started=perf_counter_ns()
        try:
            self.primary_reviews.clear()
            if w.r47:
                self.review_stalled_approach()
            queue=PriorityQueue()
            for key,task in sorted(w.detected.items()):
                if not task.responsibility_open or task.owner or key in w.managed_people:
                    continue
                elapsed=w.steps-(task.last_review if task.last_review is not None else task.detected_at)
                nearest=min((self.earliest(r.position,task.position) for r in w.robots if self.available(r)),default=1000)
                score=priority(w,task)+min(80,8*elapsed)-.6*nearest
                queue.push((-score,task.id),key)
            keys=[]
            while queue and len(keys)<12:
                key=queue.pop()
                keys.append(key)
                if not w.r5:
                    w.detected[key].last_review=w.steps
            protect_inspection = w.r47 and w.scenario == Scenario.EARTHQUAKE
            if w.r5 and len(keys) > 1:
                self._match_pending(keys, protect_inspection)
                w.backup_recovery(key for key, task in w.detected.items() if task.responsibility_open
                                  and not task.owner and key not in w.managed_people)
                return
            for key in keys:
                task=w.detected[key]
                ready=[r for r in w.robots if self.available(r)]
                ready.sort(key=lambda r:(self.earliest(r.position,task.position),r.reserve,
                                         r.id!=task.detecting_robot,r.id))
                if protect_inspection:
                    ready.sort(key=lambda r: (task.position[0] not in r.floors,
                                              self.earliest(r.position, task.position), r.reserve, r.id))
                # Evaluate contact candidates first. Rotate remote candidates after budget deferral.
                close=[r for r in ready if self.earliest(r.position,task.position)<=2]
                remote=[r for r in ready if r not in close]
                offset=self.review_offset.get(key,0)%max(1,len(remote))
                options=close+remote[offset:]+remote[:offset]
                plans=[]
                for robot in options:
                    if w.planner.remaining<=0:
                        break
                    plan,reason=self.evaluate(robot,[key])
                    if w.r5 and reason != RouteStatus.DEFERRED:
                        task.last_review = w.steps
                    if not robot.reserve:
                        self.primary_reviews.setdefault(key,{})[robot.id]=(robot,plan,reason)
                    if plan:
                        completion=plan.air_eta if plan.refuge else plan.eta
                        transfer_cost = 0
                        if protect_inspection and task.position[0] not in robot.floors:
                            # Account for an interrupted floor intake alongside rescue ETA.
                            transfer_cost = 5
                            if robot.id not in w.coordinator.designated_arrival:
                                transfer_cost += 4
                        plans.append((completion + .1 * plan.weight + transfer_cost, robot.id, robot, plan))
                        limit = 3 if protect_inspection and any(
                            task.position[0] not in bid[2].floors for bid in plans) else 2
                        if len(plans) == limit or (not transfer_cost and
                                                   self.earliest(robot.position, task.position) == 1):
                            break
                if not w.r5 or w.planner.remaining > 0 or plans:
                    self.review_offset[key]=offset+1
                if plans:
                    _,_,robot,plan=min(plans,key=lambda x:x[:2])
                    if self.take(robot, key, plan):
                        task.waiting_reason = "Assigned physical approach"
                else:
                    reason=("Planning budget exhausted" if w.planner.remaining<=0 else
                            "Waiting for an eligible robot" if not ready else
                            "Waiting for a safe route and sufficient energy")
                    w.set_waiting(task,reason)
            # Recovery sees all pending work, including candidates beyond this bounded batch.
            pending=[key for key,task in w.detected.items() if task.responsibility_open and not task.owner
                     and key not in w.managed_people]
            w.backup_recovery(pending)
        finally:
            elapsed=perf_counter_ns()-started
            self.decision_ns+=elapsed
            self.longest_decision_ns=max(self.longest_decision_ns,elapsed)
            self.decision_rounds+=1

    def telemetry(self):
        return dict(rounds=self.decision_rounds,computation_ms=self.decision_ns/1e6,
                    longest_round_ms=self.longest_decision_ns/1e6,
                    first_evaluation_ticks={self.world.detected[k].id:v for k,v in self.decision_ticks.items()})
