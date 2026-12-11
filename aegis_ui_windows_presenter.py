"""Present an OpenGL scene through a nonblocking DirectComposition flip chain."""

from ctypes import (
    POINTER, PYFUNCTYPE, Structure, WinDLL, WINFUNCTYPE, byref, cast, c_char_p, c_int,
    c_float, c_long, c_size_t, c_ubyte, c_uint, c_ulonglong, c_void_p, sizeof,
)
from uuid import UUID


_POINTER = c_void_p
_OUT = POINTER(_POINTER)
_HRESULT = c_long
_BGRA8 = 87
_FRAME_LATENCY_WAITABLE = 0x40
_PRESENT_DO_NOT_WAIT = 0x08
_STILL_DRAWING = 0x887A000A
_FRAMEBUFFER = 0x8D40
_DRAW_FRAMEBUFFER = 0x8CA9
_READ_FRAMEBUFFER = 0x8CA8
_COLOR_ATTACHMENT = 0x8CE0
_TEXTURE_2D = 0x0DE1
_SYNC_COMPLETE = 0x9117
_SYNC_READY = (0x911A, 0x911C)
_SYNC_TIMEOUT = 0x911B
_MOTION_SHADER = b"""
Texture2D<float4> previousFrame : register(t0);
Texture2D<float4> nextFrame : register(t1);
cbuffer Timing : register(b0) {
    float tween; float seconds; float hazard; float unused;
    float4 mapRect;
};

float4 vertex(uint id : SV_VertexID) : SV_Position {
    return float4(float2((id << 1) & 2, id & 2) * float2(2,-2) + float2(-1,1), 0, 1);
}

float4 pixel(float4 position : SV_Position) : SV_Target {
    int3 at = int3(position.xy, 0);
    float4 b = nextFrame.Load(at);
    if (any(position.xy < mapRect.xy) || any(position.xy >= mapRect.zw))
        return b;

    float3 color = b.rgb;
    [branch] if (tween < 1.0)
        color = lerp(previousFrame.Load(at).rgb, color, tween);
    float2 p = position.xy - mapRect.xy;
    float blueGreen = color.b - color.g;
    float water = hazard == 1 ? smoothstep(.13,.24,color.b-color.r)
        * smoothstep(.07,.16,color.g-color.r) * (1-smoothstep(.21,.34,blueGreen))
        * (1-smoothstep(.91,.99,color.b)) : 0;
    float flame = hazard == 2 ? smoothstep(.68,.86,color.r)
        * smoothstep(.28,.48,color.r-color.b) * smoothstep(.12,.25,color.g-color.b) : 0;
    float lamp = smoothstep(.15,.30,color.g-color.b) * smoothstep(.24,.42,color.g-color.r);
    float warning = smoothstep(.24,.43,color.r-color.g)
        * smoothstep(.16,.33,color.r-color.b) * (1-smoothstep(.43,.61,color.g));
    [branch] if (water > 0.0) {
        float swell = sin(seconds * 5 + p.x * .055 + p.y * .091);
        float ripple = sin(seconds * 7 - p.x * .084 + p.y * .115);
        color += water * float3(.05,.09,.10) * (swell + .42*ripple);
    }
    [branch] if (flame > 0.0) {
        float firelight = sin(seconds * 13 + p.x * .17) * sin(seconds * 17 + p.y * .11);
        color += flame * float3(.11,.058,.026) * firelight;
    }
    [branch] if (lamp > 0.0)
        color += lamp * float3(.10,.13,.11) * sin(seconds * 9 + p.y * .023);
    [branch] if (warning > 0.0)
        color += warning * float3(.09,.11,.075) * sin(seconds * 10 + p.x * .03 + p.y * .029);
    return float4(color, 1);
}
"""


class _SwapDescription(Structure):
    _fields_ = [(name, c_uint) for name in (
        "width", "height", "format", "stereo", "samples", "quality",
        "usage", "buffers", "scaling", "effect", "alpha", "flags",
    )]


class _TextureDescription(Structure):
    _fields_ = [(name, c_uint) for name in (
        "width", "height", "mips", "arrays", "format", "samples",
        "quality", "usage", "bind", "cpu_access", "misc",
    )]


def _iid(value):
    return (c_ubyte * 16).from_buffer_copy(UUID(value).bytes_le)


_TEXTURE_IID = _iid("6f15aaf2-d208-4e89-9ab4-489535d34f9c")


def _method(obj, index, result, *arguments, keep_python=False):
    address = cast(obj, POINTER(_OUT))[0][index]
    prototype = PYFUNCTYPE if keep_python and sizeof(_POINTER) == 8 else WINFUNCTYPE
    return prototype(result, _POINTER, *arguments)(address)


def _checked(result, operation):
    if result < 0:
        raise OSError(f"{operation} failed (0x{result & 0xffffffff:08X})")


def _release(obj):
    if obj:
        _method(obj, 2, c_uint)(obj)  # IUnknown::Release


def _interface(obj, guid, index=0):
    result = _POINTER()
    _checked(_method(obj, index, _HRESULT, _POINTER, _OUT)(
        obj, _iid(guid), byref(result)), "DXGI interface lookup")
    return result


class _SharedSurface:
    """A D3D texture exposed as an OpenGL color attachment."""

    def __init__(self, presenter, width, height):
        self.texture = _POINTER()
        self.gl_texture = c_uint()
        self.framebuffer = c_uint()
        self.registration = _POINTER()
        self.fence = None
        try:
            # D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET.
            desc = _TextureDescription(width, height, 1, 1, _BGRA8, 1, 0, 0, 0x28, 0, 0)
            _checked(presenter.create_texture(presenter.device, byref(desc), None, byref(self.texture)),
                     "Create interop texture")
            presenter.gen_textures(1, byref(self.gl_texture))
            # WGL_ACCESS_WRITE_DISCARD_NV.
            self.registration = _POINTER(presenter.register(
                presenter.interop, self.texture, self.gl_texture.value, _TEXTURE_2D, 2))
            if not self.registration:
                raise OSError("The driver could not register the interop texture")
            if not presenter.lock(presenter.interop, 1, byref(self.registration)):
                raise OSError("The driver could not lock the interop texture")
            try:
                presenter.gen_framebuffers(1, byref(self.framebuffer))
                presenter.bind_framebuffer(_FRAMEBUFFER, self.framebuffer.value)
                presenter.attach_texture(_FRAMEBUFFER, _COLOR_ATTACHMENT, _TEXTURE_2D, self.gl_texture.value, 0)
                if presenter.framebuffer_status(_FRAMEBUFFER) != 0x8CD5:
                    raise OSError("The interop framebuffer is incomplete")
            finally:
                presenter.bind_framebuffer(_FRAMEBUFFER, 0)
                if not presenter.unlock(presenter.interop, 1, byref(self.registration)):
                    raise OSError("The driver could not unlock the interop texture")
        except (OSError, AttributeError):
            self.close(presenter)
            raise

    def capture(self, presenter, source):
        if not presenter.lock(presenter.interop, 1, byref(self.registration)):
            raise OSError("The driver could not acquire the presentation texture")
        try:
            presenter.bind_framebuffer(_READ_FRAMEBUFFER, source)
            presenter.bind_framebuffer(_DRAW_FRAMEBUFFER, self.framebuffer.value)
            w, h = presenter.size
            # Translate OpenGL's bottom-left framebuffer into the top-down DXGI surface.
            presenter.blit(0, 0, w, h, 0, h, w, 0, 0x4000, 0x2600)
            self.fence = presenter.fence_sync(_SYNC_COMPLETE, 0)
        finally:
            presenter.bind_framebuffer(_FRAMEBUFFER, 0)
        if not self.fence:
            presenter.unlock(presenter.interop, 1, byref(self.registration))
            raise OSError("The driver could not fence the presentation texture")
        presenter.flush()

    def ready(self, presenter):
        # Keep the resource owned by OpenGL until its copy is complete. Some
        # drivers otherwise hand D3D a surface whose pixels have yet to arrive.
        status = presenter.client_wait(self.fence, 0, 0)
        if status == _SYNC_TIMEOUT:
            return False
        if status not in _SYNC_READY:
            raise OSError("The driver could not confirm the OpenGL copy")
        self._unlock(presenter)
        return True

    def _unlock(self, presenter):
        presenter.delete_sync(self.fence)
        self.fence = None
        if not presenter.unlock(presenter.interop, 1, byref(self.registration)):
            raise OSError("The driver could not release the presentation texture")

    def close(self, presenter):
        if self.fence:
            presenter.delete_sync(self.fence)
            self.fence = None
            presenter.unlock(presenter.interop, 1, byref(self.registration))
        if self.framebuffer.value:
            presenter.delete_framebuffers(1, byref(self.framebuffer))
        if self.registration:
            presenter.unregister(presenter.interop, self.registration)
        if self.gl_texture.value:
            presenter.delete_textures(1, byref(self.gl_texture))
        _release(self.texture)


class _MotionPass:
    """Blend two committed OpenGL map rasters on the Direct3D swap chain."""

    def __init__(self, presenter):
        self.surfaces = []
        self.views = (_POINTER * 2)()
        self.input_views = []
        self.empty_views = (_POINTER * 2)()
        self.target, self.constants, self.vertex, self.pixel = (_POINTER() for _ in range(4))
        self.ready = False
        self.active = False
        self.endpoint = 0
        self.binding = None
        dev, context = presenter.device, presenter.context
        self.context = context
        self.set_views = _method(context, 8, None, c_uint, c_uint, _OUT, keep_python=True)
        self.set_pixel = _method(context, 9, None, _POINTER, _POINTER, c_uint)
        self.set_vertex = _method(context, 11, None, _POINTER, _POINTER, c_uint)
        self.draw = _method(context, 13, None, c_uint, c_uint, keep_python=True)
        self.set_constants = _method(context, 16, None, c_uint, c_uint, _OUT)
        self.set_topology = _method(context, 24, None, c_uint)
        self.set_target = _method(context, 33, None, c_uint, _OUT, _POINTER, keep_python=True)
        self.set_viewport = _method(context, 44, None, c_uint, _POINTER)
        self.update = _method(context, 48, None, _POINTER, c_uint, _POINTER, _POINTER, c_uint, c_uint,
                              keep_python=True)
        width, height = presenter.size
        self.viewport = (c_float * 6)(0, 0, width, height, 0, 1)
        self.values = (c_float * 8)()
        try:
            for name, profile, method in ((b"vertex", b"vs_4_0", 12), (b"pixel", b"ps_4_0", 15)):
                self._compile(dev, name, profile, method, getattr(self, name.decode()))
            desc = (c_uint * 6)(32, 0, 4, 0, 0, 0)
            _checked(_method(dev, 3, _HRESULT, _POINTER, _POINTER, _OUT)(
                dev, byref(desc), None, byref(self.constants)), "Motion constants")
            create_view = _method(dev, 7, _HRESULT, _POINTER, _POINTER, _OUT)
            for _ in range(2):
                self.surfaces.append(_SharedSurface(presenter, width, height))
            for surface in (*presenter.surfaces, *self.surfaces):
                srv = _POINTER()
                _checked(create_view(dev, surface.texture, None, byref(srv)), "Motion input view")
                self.input_views.append(srv)
            _checked(_method(dev, 9, _HRESULT, _POINTER, _POINTER, _OUT)(
                dev, presenter.back_buffer, None, byref(self.target)), "Motion target view")
        except (OSError, AttributeError):
            self.close(presenter)
            raise

    @staticmethod
    def _compile(device, name, profile, method, shader):
        compile_shader = WinDLL("d3dcompiler_47").D3DCompile
        compile_shader.argtypes = [c_char_p, c_size_t, c_char_p, _POINTER, _POINTER,
                                   c_char_p, c_char_p, c_uint, c_uint, _OUT, _OUT]
        compile_shader.restype = _HRESULT
        blob, messages = _POINTER(), _POINTER()
        try:
            _checked(compile_shader(_MOTION_SHADER, len(_MOTION_SHADER), None, None, None, name, profile,
                                    0, 0, byref(blob), byref(messages)), "Compile animation shader")
            address = _method(blob, 3, _POINTER)(blob)
            size = _method(blob, 4, c_size_t)(blob)
            _checked(_method(device, method, _HRESULT, _POINTER, c_size_t, _POINTER, _OUT)(
                device, address, size, None, byref(shader)), "Create animation shader")
        finally:
            _release(messages)
            _release(blob)

    def capture(self, presenter, end):
        self.end_tween()
        self.endpoint = 1 - self.endpoint
        surface = self.surfaces[self.endpoint]
        if surface.fence and not surface.ready(presenter):
            return False
        surface.capture(presenter, end)
        self.binding = presenter.active, 2 + self.endpoint
        self.active = True
        return True

    def render(self, presenter, tween, seconds, effects, *, interpolate):
        if interpolate:
            surface = self.surfaces[self.endpoint]
            if surface.fence and not surface.ready(presenter):
                return False
            binding = self.binding
        else:
            binding = presenter.active, presenter.active

        ctx = self.context
        if not self.ready:
            self.set_vertex(ctx, self.vertex, None, 0)
            self.set_pixel(ctx, self.pixel, None, 0)
            self.set_constants(ctx, 0, 1, byref(self.constants))
            self.set_topology(ctx, 4)
            self.set_viewport(ctx, 1, byref(self.viewport))
            self.ready = True
        a, b = (self.input_views[index] for index in binding)
        if (self.views[0], self.views[1]) != (a.value, b.value):
            self.views[0], self.views[1] = a, b
            self.set_views(ctx, 0, 2, self.views)

        hazard, x, y, right, bottom = effects
        self.values[0], self.values[1], self.values[2] = tween, seconds, hazard
        self.values[4:] = (x, y, right, bottom)
        self.update(ctx, self.constants, 0, None, byref(self.values), 0, 0)
        self.set_target(ctx, 1, byref(self.target), None)
        self.draw(ctx, 3, 0)
        return True

    def end_tween(self):
        if self.views[0]:
            self.set_views(self.context, 0, 2, self.empty_views)
            self.views[0] = self.views[1] = None
        self.active = False

    def stop(self):
        self.end_tween()
        if self.ready:
            self.set_target(self.context, 0, None, None)
        self.ready = False

    def close(self, presenter):
        self.stop()
        for view in self.input_views:
            _release(view)
        for item in (self.target, self.constants, self.vertex, self.pixel):
            _release(item)
        for surface in self.surfaces:
            surface.close(presenter)


class WindowsPresenter:
    """Copy the latest Raylib raster to DXGI while keeping the original HWND and input."""

    def __init__(self, hwnd, width, height):
        self.device = self.context = self.swap = self.back_buffer = None
        self.composition = self.target = self.visual = self.interop = None
        self.surfaces = []
        self.motion = None
        self.size = (width, height)
        self.scene = None
        self.active = -1
        self.pending = None
        try:
            self._load_opengl()
            self._create_device(hwnd)
            self._create_surfaces()
        except (OSError, AttributeError):
            self.close()
            raise

    def _load_opengl(self):
        gl = WinDLL("opengl32")
        self._get_proc = gl.wglGetProcAddress
        self._get_proc.argtypes = [c_char_p]
        self._get_proc.restype = _POINTER
        self.open_interop = self._gl("wglDXOpenDeviceNV", _POINTER, _POINTER)
        self.close_interop = self._gl("wglDXCloseDeviceNV", c_int, _POINTER)
        self.register = self._gl("wglDXRegisterObjectNV", _POINTER, _POINTER, _POINTER, c_uint, c_uint, c_uint)
        self.unregister = self._gl("wglDXUnregisterObjectNV", c_int, _POINTER, _POINTER)
        self.lock = self._gl("wglDXLockObjectsNV", c_int, _POINTER, c_int, _OUT)
        self.unlock = self._gl("wglDXUnlockObjectsNV", c_int, _POINTER, c_int, _OUT)
        self.bind_framebuffer = self._gl("glBindFramebuffer", None, c_uint, c_uint)
        self.blit = self._gl("glBlitFramebuffer", None, *(c_int,) * 8, c_uint, c_uint)
        self.gen_framebuffers = self._gl("glGenFramebuffers", None, c_int, POINTER(c_uint))
        self.delete_framebuffers = self._gl("glDeleteFramebuffers", None, c_int, POINTER(c_uint))
        self.attach_texture = self._gl("glFramebufferTexture2D", None, c_uint, c_uint, c_uint, c_uint, c_int)
        self.framebuffer_status = self._gl("glCheckFramebufferStatus", c_uint, c_uint)
        self.fence_sync = self._gl("glFenceSync", _POINTER, c_uint, c_uint)
        self.client_wait = self._gl("glClientWaitSync", c_uint, _POINTER, c_uint, c_ulonglong)
        self.delete_sync = self._gl("glDeleteSync", None, _POINTER)
        self.flush = gl.glFlush
        self.flush.argtypes = []
        self.flush.restype = None
        self.gen_textures = gl.glGenTextures
        self.delete_textures = gl.glDeleteTextures
        for method in (self.gen_textures, self.delete_textures):
            method.argtypes = [c_int, POINTER(c_uint)]
            method.restype = None

    def _gl(self, name, result, *arguments):
        address = self._get_proc(name.encode())
        if not address or address <= 3 or address == _POINTER(-1).value:
            raise OSError(f"The OpenGL driver does not provide {name}")
        return WINFUNCTYPE(result, *arguments)(address)

    def _create_device(self, hwnd):
        self.device, self.context = _POINTER(), _POINTER()
        create = WinDLL("d3d11").D3D11CreateDevice
        create.argtypes = [
            _POINTER, c_uint, _POINTER, c_uint, _POINTER, c_uint, c_uint, _OUT, POINTER(c_uint), _OUT,
        ]
        create.restype = _HRESULT
        _checked(create(None, 1, None, 0x20, None, 0, 7, byref(self.device), None, byref(self.context)),
                 "D3D11 hardware device")
        dxgi = _interface(self.device, "54ec77fa-1377-44e6-8c32-88fd5f44c84c")
        try:
            self._create_swap(dxgi)
            self._attach_window(dxgi, hwnd)
        finally:
            _release(dxgi)
        self.interop = self.open_interop(self.device)
        if not self.interop:
            raise OSError("The OpenGL and Direct3D adapters could not share resources")
        self.create_texture = _method(self.device, 5, _HRESULT, _POINTER, _POINTER, _OUT)
        self.copy = _method(self.context, 47, None, _POINTER, _POINTER)  # CopyResource

    def _create_swap(self, dxgi):
        adapter = _POINTER()
        _checked(_method(dxgi, 7, _HRESULT, _OUT)(dxgi, byref(adapter)), "DXGI adapter")
        try:
            factory = _interface(adapter, "50c83a1c-e072-4c48-87b0-3630fa36a6d0", index=6)  # GetParent
            try:
                self.swap = _POINTER()
                # Three buffers, flip sequential, stretch scaling, opaque alpha.
                desc = _SwapDescription(*self.size, _BGRA8, 0, 1, 0, 32, 3, 0, 3, 3, _FRAME_LATENCY_WAITABLE)
                create = _method(factory, 24, _HRESULT, _POINTER, _POINTER, _POINTER, _OUT)
                _checked(create(factory, self.device, byref(desc), None, byref(self.swap)),
                         "Composition swap chain")
            finally:
                _release(factory)
        finally:
            _release(adapter)
        swap2 = _interface(self.swap, "a8be2ac4-199f-4946-b331-79599fb98de7")
        try:
            _checked(_method(swap2, 31, _HRESULT, c_uint)(swap2, 2), "SetMaximumFrameLatency")
        finally:
            _release(swap2)
        self._present = _method(self.swap, 8, _HRESULT, c_uint, c_uint)
        self._resize = _method(self.swap, 13, _HRESULT, *(c_uint,) * 5)
        self._get_buffer = _method(self.swap, 9, _HRESULT, c_uint, _POINTER, _OUT)

    def _attach_window(self, dxgi, hwnd):
        self.composition, self.target, self.visual = _POINTER(), _POINTER(), _POINTER()
        create = WinDLL("dcomp").DCompositionCreateDevice
        create.argtypes = [_POINTER, _POINTER, _OUT]
        create.restype = _HRESULT
        _checked(create(dxgi, _iid("c37ea93a-e7aa-450d-b16f-9746cb0407f3"), byref(self.composition)),
                 "DirectComposition device")
        _checked(_method(self.composition, 6, _HRESULT, _POINTER, c_int, _OUT)(
            self.composition, hwnd, True, byref(self.target)), "Attach DirectComposition to the window")
        _checked(_method(self.composition, 7, _HRESULT, _OUT)(
            self.composition, byref(self.visual)), "Create DirectComposition visual")
        _checked(_method(self.visual, 15, _HRESULT, _POINTER)(self.visual, self.swap), "SetContent")
        _checked(_method(self.target, 3, _HRESULT, _POINTER)(self.target, self.visual), "SetRoot")
        _checked(_method(self.composition, 3, _HRESULT)(self.composition), "Commit DirectComposition")

    def _create_surfaces(self):
        self.back_buffer = _POINTER()
        _checked(self._get_buffer(self.swap, 0, _TEXTURE_IID, byref(self.back_buffer)), "DXGI back buffer")
        for _ in range(2):
            self.surfaces.append(_SharedSurface(self, *self.size))
        try:
            self.motion = _MotionPass(self)
        except (OSError, AttributeError):
            self.motion = None

    def _release_surfaces(self):
        if self.motion is not None:
            self.motion.close(self)
            self.motion = None
        for surface in self.surfaces:
            surface.close(self)
        self.surfaces.clear()
        _release(self.back_buffer)
        self.back_buffer = None

    def _publish(self):
        if self.pending is not None:
            index, scene = self.pending
            if self.surfaces[index].ready(self):
                self.active, self.scene = index, scene
                self.pending = None

    def _stage_scene(self, size, scene, source):
        if size != self.size:
            self._release_surfaces()
            _checked(self._resize(self.swap, 0, *size, _BGRA8, _FRAME_LATENCY_WAITABLE), "ResizeBuffers")
            self.size, self.scene, self.active = size, None, -1
            self.pending = None
            self._create_surfaces()
        self._publish()
        if scene != self.scene and self.pending is None:
            index = (self.active + 1) % len(self.surfaces)
            if self.motion is not None:
                # Release shader resource bindings before OpenGL writes a raster.
                self.motion.end_tween()
            self.surfaces[index].capture(self, source)
            self.pending = index, scene
            self._publish()
        return self.active >= 0

    def stage(self, size, scene, source, *, effects=None, seconds=0):
        if not self._stage_scene(size, scene, source):
            return False
        if effects is not None and self.motion is not None:
            return self.motion.render(self, 1, seconds, effects, interpolate=False)
        if self.motion is not None and self.motion.ready:
            self.motion.stop()
        self.copy(self.context, self.back_buffer, self.surfaces[self.active].texture)
        return True

    def prepare_motion(self, size, scene, start, end):
        if self.motion is None or self.size != size:
            return False
        self._publish()
        if self.scene != scene and self.pending is None:
            self._stage_scene(size, scene, start)
        return self.active >= 0 and self.motion.capture(self, end)

    def draw_motion(self, size, tween, seconds, effects):
        return (self.motion is not None and self.motion.active and self.size == size
                and self.motion.render(self, tween, seconds, effects, interpolate=True))

    def stop_motion(self):
        if self.motion is not None:
            self.motion.end_tween()

    def present(self):
        # Give queued animation frames a refresh while keeping the window
        # thread free if the compositor's queue is already full.
        result = self._present(self.swap, 1, _PRESENT_DO_NOT_WAIT)
        if (result & 0xffffffff) == _STILL_DRAWING:
            return False
        # Some compositors report the informational OCCLUDED status while
        # continuing to latch the chain. Only a busy queue rejects submission.
        _checked(result, "DXGI present")
        return True

    def close(self):
        if self.target and self.composition:
            _method(self.target, 3, _HRESULT, _POINTER)(self.target, None)
            _method(self.composition, 3, _HRESULT)(self.composition)
        self._release_surfaces()
        if self.interop:
            self.close_interop(self.interop)
        for obj in (self.visual, self.target, self.composition, self.swap, self.context, self.device):
            _release(obj)
