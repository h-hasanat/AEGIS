"""GPU batches for isometric architecture, interleaved with moving actors."""
from array import array
from bisect import bisect_right
from math import cos, sin, tau

import raylib as rl
from aegis_ui_interior import sprite_padding, sprite_scale


class FireSprites:
    """Animated flames and smoke baked once for all burning cells."""

    WIDTH, HEIGHT, FRAMES = 48, 68, 12

    def __init__(self):
        width, height = self.WIDTH, self.HEIGHT
        image = rl.LoadRenderTexture(width * self.FRAMES, height)
        self.image = image if rl.IsRenderTextureValid(image) else None
        if self.image is None:
            if image.id:
                rl.UnloadRenderTexture(image)
            return
        rl.BeginTextureMode(image)
        try:
            rl.ClearBackground((0, 0, 0, 0))
            for frame in range(self.FRAMES):
                phase = tau * frame / self.FRAMES
                x, ground = frame * width + width // 2, height - 6
                for lift, radius, alpha in ((48, 11, 98), (37, 10, 132), (28, 7, 120)):
                    sway = 4 * sin(phase + lift * .1) + lift * .12
                    rl.DrawCircleGradient((x + sway, ground - lift + 2*cos(phase)),
                                          radius, (91, 103, 116, alpha), (49, 61, 77, 0))
                rl.DrawEllipse(x, ground + 1, 19, 5, (255, 117, 35, 95))
                rl.DrawEllipse(x, ground, 12, 3.5, (255, 151, 56, 125))
                for shift, lift in ((-10, 18), (7, 27), (-1, 35)):
                    sway = 4 * sin(phase + shift * .32)
                    top = ground - lift + 4 * cos(phase + shift * .4)
                    left, right = x + shift - 6, x + shift + 6
                    tip = x + shift + sway
                    rl.DrawEllipse(round(x + shift), ground - 4, 7, 5, (248, 85, 24, 245))
                    bend = (x + shift - sway * .30, (ground + top) * .48)
                    rl.DrawTriangle((left, ground - 3), (right, ground - 3), bend, (239, 77, 24, 244))
                    rl.DrawTriangle((left + 2, ground - 3), (right - 2, ground - 3), (tip, top),
                                    (255, 136, 44, 244))
                    rl.DrawTriangle((left + 3, ground - 3), (right - 2, ground - 3),
                                    (tip - sway*.24, (ground + top) * .5 - 2), (255, 205, 76, 255))
                for offset, lift in ((-11, 34), (10, 39)):
                    rl.DrawCircleV((x + offset + 2*sin(phase), ground-lift+3*cos(phase)), 1.0,
                                   (255, 165, 56, 170))
        finally:
            rl.EndTextureMode()
        rl.SetTextureFilter(image.texture, rl.TEXTURE_FILTER_BILINEAR)

    def draw(self, x, y, zoom, level, frame):
        width, height = self.WIDTH, self.HEIGHT
        scale = zoom * (.78 + .17 * level)
        rl.DrawTexturePro(self.image.texture, (frame * width, 0, width, -height),
                          (x - width*scale/2, y - (height-6)*scale, width*scale, height*scale),
                          (0, 0), 0, (255, 255, 255, 255))

    def close(self):
        if self.image is not None:
            rl.UnloadRenderTexture(self.image)
            self.image = None


class WallBatches:
    def __init__(self, sprites, tile_width, tile_height):
        self.tile_width = tile_width
        self.tile_height = tile_height
        self.floors = {}
        self.regions = {}
        self.atlas = None
        self.site = None
        if not sprites:
            return
        gutter = 12
        width = sum(sprite.texture.width + 2 * gutter for sprite in sprites.values())
        height = max(sprite.texture.height for sprite in sprites.values()) + 2 * gutter
        atlas = rl.LoadRenderTexture(width, height)
        if not rl.IsRenderTextureValid(atlas):
            return
        self.atlas = atlas
        rl.BeginTextureMode(atlas)
        rl.ClearBackground((0, 0, 0, 0))
        # Copy each already shaded sprite without applying its alpha twice.
        rl.rlSetBlendFactors(rl.RL_ONE, rl.RL_ZERO, rl.RL_FUNC_ADD)
        rl.BeginBlendMode(rl.BLEND_CUSTOM)
        left = gutter
        try:
            for key, sprite in sprites.items():
                w, h = sprite.texture.width, sprite.texture.height
                rl.DrawTexturePro(sprite.texture, (0, 0, w, -h), (left, gutter, w, h),
                                  (0, 0), 0, (255, 255, 255, 255))
                scale = sprite_scale(key[1])
                self.regions[key] = (w/scale, h/scale, left/width, (left+w)/width,
                                     1-gutter/height, 1-(h+gutter)/height)
                left += w + 2 * gutter
        finally:
            rl.EndBlendMode()
            rl.EndTextureMode()
        rl.GenTextureMipmaps(rl.ffi.addressof(atlas, "texture"))
        rl.SetTextureFilter(atlas.texture, rl.TEXTURE_FILTER_TRILINEAR)
        # Overview compresses these sprites more vertically than horizontally.
        # Preserve the long edges while the mipmaps filter the short edges.
        rl.SetTextureFilter(atlas.texture, rl.TEXTURE_FILTER_ANISOTROPIC_4X)
        self.shader = rl.rlGetShaderIdDefault()
        self.locs = rl.rlGetShaderLocsDefault()
        self.white = rl.ffi.new("float[4]", (1, 1, 1, 1))
        self.texture_slot = rl.ffi.new("int *", 0)

    def update_site(self, tiles):
        if self.site is not None:
            rl.UnloadMesh(self.site[0])
            self.site = None
        if self.atlas is None or not tiles:
            return
        positions, uv, colors = array("f"), array("f"), bytearray()
        dx, dy = self.tile_width / 2, self.tile_height / 2
        for (col, row), _, fill, _ in tiles:
            x, y = (col - row) * dx, (col + row) * dy
            positions.extend((x,y,0, x-dx,y+dy,0, x,y+2*dy,0,
                              x,y,0, x,y+2*dy,0, x+dx,y+dy,0))
            uv.extend((.5, .5) * 6)
            colors.extend(bytes(fill) * 6)
        count = len(positions) // 3
        mesh = rl.ffi.new("Mesh *", {
            "vertexCount": count, "triangleCount": count // 3,
            "vertices": rl.ffi.cast("float *", rl.ffi.from_buffer(positions)),
            "texcoords": rl.ffi.cast("float *", rl.ffi.from_buffer(uv)),
            "colors": rl.ffi.cast("unsigned char *", rl.ffi.from_buffer(colors)),
        })
        rl.UploadMesh(mesh, False)
        mesh.vertices = mesh.texcoords = mesh.colors = rl.ffi.NULL
        self.site = mesh

    def draw_site(self, anchor, zoom, horizontal_scale=1.0):
        if self.site is None or not self.site.vaoId:
            return False
        matrix = self.scene_matrix(anchor, zoom, horizontal_scale)
        self._draw_range(self.site, matrix, 0, self.site.vertexCount // 6, vertex_colors=True)
        return True

    def update(self, floor, scenery, draw_block):
        if self.atlas is None:
            return scenery
        walls, details = [], []
        for sprite in scenery:
            _, _, draw, args = sprite
            if draw == draw_block and len(args) == 4 and (args[1], args[2]) in self.regions:
                walls.append(sprite)
            else:
                details.append(sprite)
        walls.sort(key=lambda item: item[:2])
        existing = self.floors.get(floor)
        if existing is None or existing[0] != walls:
            if existing is not None and existing[1] is not None:
                rl.UnloadMesh(existing[1][0])
            mesh = self._upload(walls) if walls else None
            self.floors[floor] = (walls, mesh, [sprite[:2] for sprite in walls])
        return details

    def _upload(self, walls):
        positions, texcoords = array("f"), array("f")
        tile_width, tile_height = self.tile_width, self.tile_height
        for _, _, _, ((col, row), height, color, _) in walls:
            width, length, u0, u1, v0, v1 = self.regions[height, color]
            extra_x, extra_y = sprite_padding(color)
            x = (col - row - 1) * tile_width / 2 - 2 - extra_x
            y = (col + row) * tile_height / 2 - height - 2 - extra_y
            right, bottom = x + width, y + length
            positions.extend((x,y,0, x,bottom,0, right,bottom,0, x,y,0, right,bottom,0, right,y,0))
            texcoords.extend((u0,v0, u0,v1, u1,v1, u0,v0, u1,v1, u1,v0))
        mesh = rl.ffi.new("Mesh *", {
            "vertexCount": len(walls) * 6, "triangleCount": len(walls) * 2,
            "vertices": rl.ffi.cast("float *", rl.ffi.from_buffer(positions)),
            "texcoords": rl.ffi.cast("float *", rl.ffi.from_buffer(texcoords)),
        })
        rl.UploadMesh(mesh, False)
        # UploadMesh copied these two borrowed arrays into GPU buffers.
        mesh.vertices = mesh.texcoords = rl.ffi.NULL
        return mesh

    def draw(self, floor, anchor, zoom, scene, *, horizontal_scale=1.0):
        entry = self.floors.get(floor)
        if entry is None or entry[1] is None:
            for _, _, draw, args in scene:
                draw(*args)
            return
        sprites, mesh, keys = entry
        if not mesh.vaoId:
            for _, _, draw, args in sorted((*sprites, *scene), key=lambda item: item[:2]):
                draw(*args)
            return
        matrix = self.scene_matrix(anchor, zoom, horizontal_scale)
        start = 0
        for depth, col, draw, args in scene:
            end = bisect_right(keys, (depth, col), lo=start)
            self._draw_range(mesh, matrix, start, end)
            draw(*args)
            start = end
        self._draw_range(mesh, matrix, start, len(keys))

    @staticmethod
    def scene_matrix(anchor, zoom, horizontal_scale):
        transform = rl.MatrixTranslate(*anchor, 0)
        transform.m0 = zoom * horizontal_scale
        transform.m5 = zoom
        modelview = rl.MatrixMultiply(transform, rl.rlGetMatrixModelview())
        return rl.MatrixMultiply(modelview, rl.rlGetMatrixProjection())

    def _draw_range(self, mesh, matrix, start, end, *, vertex_colors=False):
        if start == end:
            return
        rl.rlDrawRenderBatchActive()
        rl.rlEnableShader(self.shader)
        rl.rlSetUniformMatrix(self.locs[rl.SHADER_LOC_MATRIX_MVP], matrix)
        rl.rlSetUniform(self.locs[rl.SHADER_LOC_COLOR_DIFFUSE], self.white, rl.SHADER_UNIFORM_VEC4, 1)
        rl.rlSetUniform(self.locs[rl.SHADER_LOC_MAP_DIFFUSE], self.texture_slot, rl.SHADER_UNIFORM_INT, 1)
        rl.rlActiveTextureSlot(0)
        rl.rlEnableTexture(rl.rlGetTextureIdDefault() if vertex_colors else self.atlas.texture.id)
        rl.rlEnableVertexArray(mesh.vaoId)
        if not vertex_colors:
            rl.rlSetVertexAttributeDefault(rl.RL_DEFAULT_SHADER_ATTRIB_LOCATION_COLOR, self.white,
                                           rl.SHADER_ATTRIB_VEC4, 4)
        rl.rlDrawVertexArray(start * 6, (end - start) * 6)
        rl.rlDisableVertexArray()
        rl.rlDisableTexture()
        rl.rlDisableShader()

    def close(self):
        for _, mesh, _ in self.floors.values():
            if mesh is not None:
                rl.UnloadMesh(mesh[0])
        self.floors.clear()
        if self.site is not None:
            rl.UnloadMesh(self.site[0])
            self.site = None
        if self.atlas is not None:
            rl.UnloadRenderTexture(self.atlas)
