module Garnet::D3D12::Execution
  class Device
    @depth_3d : Texture?
    @scene_depth_3d : Texture?
    @ssao_3d : Texture?
    # Multisampled color and depth attachments, and the extent, sample count
    # and format they were made for.
    @msaa_color_3d : Texture?
    @msaa_depth_3d : Texture?
    @msaa_key_3d : Tuple(Int32, Int32, Int32, Graphics::ColorFormat)?
    @zero_vertices_3d : Buffer?
    # Mesh pipelines by format, program, alpha mode, depth write, double
    # sidedness, flipped culling, sample count and debug mode (`DebugMode3D`).
    @pipelines_3d = {} of PipelineKey3D => DX::PipelineState
    @edge_pipelines_3d = {} of Tuple(Graphics::ColorFormat, Int32) => DX::PipelineState
    @ssao_blur_pipelines_3d = {} of Tuple(Graphics::ColorFormat, Int32) => DX::PipelineState
    @ssao_raw_pipeline_3d : DX::PipelineState?
    @resolve_depth_pipeline_3d : DX::PipelineState?

    private alias PipelineKey3D = Tuple(Graphics::ColorFormat, Graphics::Vertex3D?, Graphics::Fragment3D?, Graphics::Alpha3D, Bool, Bool, Bool, Int32, DebugMode3D)
    private alias EdgeShaders = Graphics::Shaders::Edges3D
    private alias SsaoShaders = Graphics::Shaders::Ssao3D
    private alias MeshShaders = Graphics::Shaders::Mesh3D

    # How the mesh pipelines of a debug view differ from the lit ones.
    enum DebugMode3D
      # The material's own state.
      None
      # Triangles rasterized as lines (`D3D12_FILL_MODE_WIREFRAME`).
      Wireframe
      # Additive (ONE, ONE) blending with no depth test or writes.
      Overdraw

      def self.for(view : Graphics::DebugView3D) : self
        case view
        when .wireframe? then Wireframe
        when .overdraw?  then Overdraw
        else                  None
        end
      end
    end

    # Bytes per vertex of each stream, by attribute location: position, UV,
    # normal, joint indices, joint weights, color, UV sets 1-3, and tangent.
    VERTEX_STRIDES_3D = {12, 8, 12, 16, 16, 16, 8, 8, 8, 16}
    VERTEX_FORMATS_3D = {DX::Format::R32G32B32Float, DX::Format::R32G32Float, DX::Format::R32G32B32Float,
                         DX::Format::R32G32B32A32Float, DX::Format::R32G32B32A32Float, DX::Format::R32G32B32A32Float,
                         DX::Format::R32G32Float, DX::Format::R32G32Float, DX::Format::R32G32Float,
                         DX::Format::R32G32B32A32Float}
    PHYSICAL_MAPS_3D = {"metallicRoughnessMap", "normalMap", "occlusionMap", "emissiveMap"}
    # The material parameter block of custom programs.
    PARAMETER_REGISTER_3D = 9

    # Direct3D 12 always rasterizes wireframe fill.
    def wireframe_3d? : Bool
      true
    end

    # A zero-filled vertex buffer at least *vertices* × 16 bytes long, which
    # stands in for the streams a mesh lacks. Call it before recording a
    # pass: growing replaces the buffer.
    def zero_vertices_3d(vertices : Int32) : Buffer
      needed = {vertices, 1}.max * 16
      existing = @zero_vertices_3d
      return existing if existing && existing.size >= needed
      buffer = upload_buffer(Bytes.new(::Math.pw2ceil(needed)))
      existing.try &.close
      @zero_vertices_3d = buffer
    end

    # The largest sample count no greater than *requested* that this device
    # renders color and depth attachments with. Multisampled depth is
    # resolved by a shader, so frames that read depth multisample too.
    def supported_msaa_3d(requested : Int32, reads_depth : Bool) : Int32
      Graphics::RenderTarget.supported_msaa(requested) do |count|
        @native.multisample?(DX::Format::R8G8B8A8Unorm, count) && @native.multisample?(DX::Format::D32Float, count)
      end
    end

    # Encodes one 3D frame: opaque draws (phase 0), optional raw SSAO into
    # scratch (3), screen-space depth overlays (1), then the remaining
    # outline/blended draws (2); or everything at once (-1) when nothing
    # reads depth.
    #
    # With *samples* above 1 (see `#supported_msaa_3d`), the phases draw
    # into multisampled color and depth; the color is resolved into the
    # output at the end, and before depth is first read its sample 0 is
    # copied into the single-sampled depth buffer by a full-screen pass.
    #
    # The block draws each phase; phase 1 runs as two calls, 1 for the SSAO
    # blur and 4 for the edge lines. With a *label*, the mesh phases are
    # timed under it and the SSAO and edge work as `ssao` and `edges`.
    def render_3d(frame : Graphics::Frame3D, edges = false, ssao = false, scene_depth = false,
                  samples : Int32 = 1, label : String? = nil, & : DX::GraphicsCommandList, Int32 ->) : Texture
      check
      raise Graphics::Error.new("Render already active") if @active_output
      target = frame.target
      phases = if ssao
                 [0, 3, 1, 2]
               elsif edges
                 [0, 1, 2]
               elsif scene_depth
                 [0, 2]
               else
                 [-1]
               end
      output = allocate_texture(target.width, target.height, false, target: true, format: color_format(target.format),
        state: DX::ResourceStates::RenderTarget)
      begin
        depth = depth_3d(target.width, target.height)
        scene = scene_depth_3d(target.width, target.height)
        ao = ssao ? ssao_texture_3d(target.width, target.height) : nil
        msaa = samples > 1 ? msaa_attachments_3d(target, samples) : nil
        color_target = msaa ? msaa[0] : output
        depth_target = msaa ? msaa[1] : depth
        clear = frame.clear
        color = {clear.red * clear.alpha, clear.green * clear.alpha, clear.blue * clear.alpha, clear.alpha}
        command do |list|
          clock = label && pass_clock_3d(list, phases, edges, ssao)
          exposed = false
          transition(list, color_target, DX::ResourceStates::RenderTarget)
          transition(list, depth_target, DX::ResourceStates::DepthWrite)
          list.clear_render_target_view(rtv(color_target), color)
          list.clear_depth_stencil_view(dsv(depth_target))
          phases.each do |phase|
            case phase
            when 3
              exposed ||= expose_depth_3d(list, msaa, depth)
              scratch = ao || raise Graphics::Error.new("SSAO phase without its scratch target")
              transition(list, scratch, DX::ResourceStates::RenderTarget)
              list.set_render_targets([rtv(scratch)])
              viewport_3d(list, target)
              timed_3d(clock, "ssao") { yield list, 3 }
              transition(list, scratch, DX::ResourceStates::AllShaderResource)
            when 1
              exposed ||= expose_depth_3d(list, msaa, depth)
              list.set_render_targets([rtv(color_target)])
              viewport_3d(list, target)
              timed_3d(clock, "ssao") { yield list, 1 } if ssao
              timed_3d(clock, "edges") { yield list, 4 } if edges
            else
              if phase == 2
                if scene_depth
                  exposed ||= expose_depth_3d(list, msaa, depth)
                  copy_depth_3d(list, depth, scene)
                end
                transition(list, depth_target, DX::ResourceStates::DepthWrite)
              end
              list.set_render_targets([rtv(color_target)], dsv(depth_target))
              viewport_3d(list, target)
              timed_3d(clock, label || "scene") { yield list, {phase, 0}.max }
            end
          end
          if msaa
            transition(list, msaa[0], DX::ResourceStates::ResolveSource)
            transition(list, output, DX::ResourceStates::ResolveDest)
            list.resolve_subresource(output.handle, 0, msaa[0].handle, 0, color_format(target.format))
          end
          transition(list, output, DX::ResourceStates::AllShaderResource)
          clock.try &.finish
        end
      rescue error
        output.close
        raise error
      end
      output
    end

    private def viewport_3d(list : DX::GraphicsCommandList, target : Graphics::RenderTarget) : Nil
      list.set_viewport(0, 0, target.width, target.height)
      list.set_scissor_rect(0, 0, target.width, target.height)
    end

    # A clock over the queries one frame's *phases* need (two per timed
    # span), or `nil` when the frame has no room left.
    private def pass_clock_3d(list : DX::GraphicsCommandList, phases : Array(Int32), edges : Bool, ssao : Bool) : PassClock?
      count = phases.count { |phase| phase != 1 } * 2 + (edges ? 2 : 0) + (ssao ? 2 : 0)
      timer = self.timer
      first = timer.reserve(count) || return
      PassClock.new(timer, list, first)
    end

    private def timed_3d(clock : PassClock?, name : String, &) : Nil
      if clock
        clock.time(name) { yield }
      else
        yield
      end
    end

    # Makes the single-sampled depth buffer readable by shaders: with
    # multisampling, first writes each pixel's sample 0 of the multisampled
    # depth into it. Returns `true`.
    private def expose_depth_3d(list : DX::GraphicsCommandList, msaa : Tuple(Texture, Texture)?, depth : Texture) : Bool
      readable = DX::ResourceStates::DepthRead | DX::ResourceStates::AllShaderResource
      if msaa
        samples = msaa[1]
        transition(list, samples, readable)
        transition(list, depth, DX::ResourceStates::DepthWrite)
        layout = layout(:resolve_depth) { InternalShaders::RESOLVE_DEPTH_REGISTERS }
        list.set_render_targets([] of DX::CPUDescriptorHandle, dsv(depth))
        list.set_graphics_root_signature(layout.signature)
        list.set_pipeline_state(resolve_depth_pipeline_3d(layout))
        list.set_primitive_topology(DX::PrimitiveTopology::Trianglelist)
        bind_textures(list, layout, [nil, samples])
        list.draw_instanced(3)
        transition(list, samples, DX::ResourceStates::DepthWrite)
      end
      transition(list, depth, readable)
      true
    end

    private def resolve_depth_pipeline_3d(layout : RootLayout) : DX::PipelineState
      @resolve_depth_pipeline_3d ||= begin
        vertex = ShaderCache.compile(InternalShaders::FULLSCREEN, "vs_5_1", "vs_main")
        fragment = ShaderCache.compile(InternalShaders::FULLSCREEN, "ps_5_1", "resolve_depth_main")
        desc = DX::GraphicsPipelineDesc.new(layout.signature, vertex, fragment)
        desc.render_target_formats = [] of DX::Format
        desc.depth_stencil = DX.depth_stencil_desc(depth: true, write: true, function: DX::ComparisonFunc::Always)
        desc.depth_stencil_format = DX::Format::D32Float
        @native.create_graphics_pipeline_state(desc)
      end
    end

    # Copies the (readable) depth buffer into the scene-depth texture that
    # soft materials sample in phase 2.
    private def copy_depth_3d(list : DX::GraphicsCommandList, depth : Texture, scene : Texture) : Nil
      transition(list, depth, DX::ResourceStates::CopySource)
      transition(list, scene, DX::ResourceStates::CopyDest)
      list.copy_resource(scene.handle, depth.handle)
      transition(list, scene, DX::ResourceStates::AllShaderResource)
      transition(list, depth, DX::ResourceStates::DepthRead | DX::ResourceStates::AllShaderResource)
    end

    # Multisampled color and depth attachments for *target*, reused while
    # its extent, format and *samples* stay the same.
    private def msaa_attachments_3d(target : Graphics::RenderTarget, samples : Int32) : Tuple(Texture, Texture)
      key = {target.width, target.height, samples, target.format}
      color, depth = @msaa_color_3d, @msaa_depth_3d
      return {color, depth} if color && depth && @msaa_key_3d == key
      color.try &.close
      depth.try &.close
      @msaa_color_3d = @msaa_depth_3d = nil
      @msaa_key_3d = nil
      color = allocate_attachment(target.width, target.height, color_format(target.format), samples, depth: false, readable: false)
      depth = allocate_attachment(target.width, target.height, DX::Format::D32Float, samples, depth: true)
      @msaa_color_3d, @msaa_depth_3d, @msaa_key_3d = color, depth, key
      {color, depth}
    rescue error
      color.try &.close
      raise error
    end

    private def depth_3d(width : Int32, height : Int32) : Texture
      old = @depth_3d
      return old if old && old.width == width && old.height == height
      output = allocate_attachment(width, height, DX::Format::D32Float, 1, depth: true)
      old.try &.close
      @depth_3d = output
    end

    private def scene_depth_3d(width : Int32, height : Int32) : Texture
      old = @scene_depth_3d
      return old if old && old.width == width && old.height == height
      output = allocate_depth_copy(width, height)
      old.try &.close
      @scene_depth_3d = output
    end

    private def ssao_texture_3d(width : Int32, height : Int32) : Texture
      old = @ssao_3d
      return old if old && old.width == width && old.height == height
      output = allocate_texture(width, height, false, target: true)
      old.try &.close
      @ssao_3d = output
    end

    private def layout_3d : RootLayout
      layout(:mesh3d) { MeshShaders::HLSL_REGISTERS + [{"parameters", :cbv, PARAMETER_REGISTER_3D, 0}] }
    end

    # Draws *batch* with *block*, its packed Draw3D uniforms, and
    # *parameters*, its material's parameter block. *streams* holds the
    # vertex buffers by attribute location; `#zero_vertices_3d` stands in for
    # missing ones. *lightmap* is the material's baked lightmap, if any,
    # sampled with *lightmap_sampler*; textures nothing fills read as null
    # views.
    def draw_3d(list : DX::GraphicsCommandList, batch : Graphics::DrawBatch3D, block : Bytes, parameters : Bytes?,
                streams : StaticArray(Buffer?, 10), indices : Buffer, texture : Texture, shadow : Texture, specular : Texture,
                maps : Array(Tuple(Texture, Graphics::Sampler3D)), lightmap : Texture?, lightmap_sampler : Graphics::Sampler3D,
                format : Graphics::ColorFormat, program : Graphics::Fragment3D?, flip_cull : Bool = false, samples : Int32 = 1,
                debug : DebugMode3D = DebugMode3D::None, *, probe_volume : Texture? = nil, cluster_data : Texture? = nil,
                vertex : Graphics::Vertex3D? = nil, morph_targets : Texture? = nil,
                reflection_probe : Texture? = nil, cluster_grid : Texture? = nil,
                instance_matrices : Bytes? = nil) : Nil
      draw = batch.draw
      material = draw.material
      layout = layout_3d
      alpha_key = material.alpha.translucent? ? material.alpha : Graphics::Alpha3D::Opaque
      program = nil unless debug.none?
      vertex = nil unless debug.none?
      key = {format, vertex, program, alpha_key, material.depth_write?, material.double_sided?, flip_cull, samples, debug}
      pipeline = @pipelines_3d[key] ||= make_pipeline_3d(key, layout)
      scene = @scene_depth_3d || raise Graphics::Error.new("3D draw outside a 3D frame")
      zeros = @zero_vertices_3d || raise ArgumentError.new("Reserve zero vertices before drawing")
      raise ArgumentError.new("Zero vertex buffer is smaller than the mesh") if zeros.size < draw.mesh.vertex_count * 16
      list.set_graphics_root_signature(layout.signature)
      list.set_pipeline_state(pipeline)
      list.set_primitive_topology(DX::PrimitiveTopology::Trianglelist)
      address = bind_constants(list, layout, MeshShaders::BINDINGS["draw"], block)
      if values = parameters
        bind_constants(list, layout, PARAMETER_REGISTER_3D, values)
      else
        bind_constants(list, layout, PARAMETER_REGISTER_3D, address)
      end
      bindings = MeshShaders::BINDINGS
      repeat_u = sampler_3d(Graphics::Sampler3D.new(wrap_u: :repeat))
      textures = Array(Texture?).new(layout.srv_count, nil)
      textures[bindings["base"]] = texture
      textures[bindings["shadowImage"]] = shadow
      textures[bindings["specularImage"]] = specular
      textures[bindings["sceneDepthImage"]] = scene
      samplers = {
        bindings["base"]                 => sampler_3d(material.sampler.for_levels(texture.levels)),
        bindings["shadowImage"]          => NEAREST,
        bindings["specularImage"]        => repeat_u,
        bindings["sceneDepthImage"]      => NEAREST,
        bindings["probeVolumeImage"]     => LINEAR,
        bindings["clusterDataImage"]     => NEAREST,
        bindings["morphTargetsImage"]    => NEAREST,
        bindings["reflectionProbeImage"] => repeat_u,
        bindings["clusterGridImage"]     => NEAREST,
      }
      maps.each_with_index do |(map, settings), index|
        textures[bindings[PHYSICAL_MAPS_3D[index]]] = map
        samplers[bindings[PHYSICAL_MAPS_3D[index]]] = sampler_3d(settings.for_levels(map.levels))
      end
      if baked = lightmap
        textures[bindings["lightmapImage"]] = baked
        samplers[bindings["lightmapImage"]] = sampler_3d(lightmap_sampler.for_levels(baked.levels))
      end
      textures[bindings["probeVolumeImage"]] = probe_volume if probe_volume
      textures[bindings["clusterDataImage"]] = cluster_data if cluster_data
      textures[bindings["morphTargetsImage"]] = morph_targets if morph_targets
      textures[bindings["reflectionProbeImage"]] = reflection_probe if reflection_probe
      textures[bindings["clusterGridImage"]] = cluster_grid if cluster_grid
      textures.each { |value| value.try { |sampled| transition(list, sampled, DX::ResourceStates::AllShaderResource) unless sampled.depth? } }
      bind_textures(list, layout, textures)
      bind_samplers(list, layout, samplers)
      views = Array(DX::VertexBufferView).new(streams.size + 1) do |index|
        if index < streams.size
          vertex_view(streams[index] || zeros, VERTEX_STRIDES_3D[index])
        elsif inst_bytes = instance_matrices
          inst_address = current_slot.uploads.write(inst_bytes).address
          DX::VertexBufferView.new(buffer_location: inst_address, size_in_bytes: inst_bytes.size.to_u32, stride_in_bytes: 64_u32)
        else
          vertex_view(zeros, 64)
        end
      end
      list.set_vertex_buffers(0, views)
      list.set_index_buffer(index_view(indices))
      list.draw_indexed_instanced(draw.mesh.indices.size, batch.size, 0, 0, 0)
    end

    private def make_pipeline_3d(key : PipelineKey3D, layout : RootLayout) : DX::PipelineState
      format, vertex_program, program, alpha, depth_write, double_sided, flip_cull, samples, debug = key
      vertex_source = vertex_program ? vertex_program.hlsl : MeshShaders::MESH3D_VERTEX.hlsl
      raise Graphics::BackendError.new("Material vertex program #{vertex_program.try(&.name)} has no HLSL") if vertex_source.empty?
      vertex = ShaderCache.compile(vertex_source, "vs_5_1")
      source = program ? program.hlsl : MeshShaders::MESH3D_FRAGMENT.hlsl
      raise Graphics::BackendError.new("Material program #{program.try(&.name)} has no HLSL") if source.empty?
      fragment = ShaderCache.compile(source, "ps_5_1")
      desc = DX::GraphicsPipelineDesc.new(layout.signature, vertex, fragment)
      elements = VERTEX_FORMATS_3D.map_with_index do |vertex_format, index|
        DX::InputElement.new("TEXCOORD", vertex_format, 0_u32, index.to_u32, index.to_u32)
      end.to_a
      4.times do |col|
        elements << DX::InputElement.new("TEXCOORD", DX::Format::R32G32B32A32Float, (col * 16).to_u32,
          (10 + col).to_u32, 10_u32, DX::InputClassification::PerInstanceData, 1_u32)
      end
      desc.input_layout = elements
      desc.rasterizer = DX.rasterizer_desc(debug.wireframe? ? DX::FillMode::Wireframe : DX::FillMode::Solid,
        double_sided ? DX::CullMode::None : DX::CullMode::Back, front_counter_clockwise: !flip_cull, multisample: samples > 1)
      overdraw = debug.overdraw?
      desc.depth_stencil = DX.depth_stencil_desc(depth: !overdraw, write: depth_write && !overdraw, function: DX::ComparisonFunc::Less)
      desc.blend = DX.blend_desc(blend_3d(alpha, overdraw))
      desc.render_target_formats = [color_format(format)]
      desc.depth_stencil_format = DX::Format::D32Float
      desc.sample_count = samples
      @native.create_graphics_pipeline_state(desc)
    end

    private def blend_3d(alpha : Graphics::Alpha3D, overdraw : Bool) : DX::RenderTargetBlendDesc
      target = DX.premultiplied_blend_target
      if overdraw
        target.dest_blend = DX::Blend::One
        target.dest_blend_alpha = DX::Blend::One
      elsif alpha.additive?
        target.src_blend_alpha = DX::Blend::Zero
        target.dest_blend = DX::Blend::One
        target.dest_blend_alpha = DX::Blend::One
      elsif alpha.multiply?
        target.src_blend = DX::Blend::DestColor
        target.dest_blend = DX::Blend::Zero
        target.src_blend_alpha = DX::Blend::Zero
        target.dest_blend_alpha = DX::Blend::One
      else
        target.blend_enable = alpha.blend? ? 1 : 0
      end
      target
    end

    # Draws the edge lines in phase 1 of `#render_3d`; *bytes* is the packed
    # `EdgeUniforms` block.
    def draw_edges_3d(list : DX::GraphicsCommandList, format : Graphics::ColorFormat, bytes : Bytes, samples : Int32 = 1) : Nil
      layout = layout(:edges) { EdgeShaders::HLSL_REGISTERS }
      pipeline = @edge_pipelines_3d[{format, samples}] ||= screen_pipeline_3d(layout, EdgeShaders::EDGES_VERTEX,
        EdgeShaders::EDGES_FRAGMENT, color_format(format), samples, blend: true)
      draw_screen_3d(list, layout, pipeline, bytes, [@depth_3d])
    end

    # Computes raw occlusion into the scratch target in phase 3; *bytes* is
    # the packed `SsaoUniforms` block.
    def draw_ssao_raw_3d(list : DX::GraphicsCommandList, bytes : Bytes) : Nil
      layout = layout(:ssao) { SsaoShaders::HLSL_REGISTERS }
      pipeline = @ssao_raw_pipeline_3d ||= screen_pipeline_3d(layout, SsaoShaders::SSAO_VERTEX,
        SsaoShaders::SSAO_FRAGMENT, DX::Format::R8G8B8A8Unorm, 1, blend: false)
      draw_screen_3d(list, layout, pipeline, bytes, [@depth_3d])
    end

    def draw_ssao_blur_3d(list : DX::GraphicsCommandList, format : Graphics::ColorFormat, bytes : Bytes, samples : Int32 = 1) : Nil
      layout = layout(:ssao) { SsaoShaders::HLSL_REGISTERS }
      pipeline = @ssao_blur_pipelines_3d[{format, samples}] ||= screen_pipeline_3d(layout, SsaoShaders::SSAO_VERTEX,
        SsaoShaders::SSAO_BLUR_FRAGMENT, color_format(format), samples, blend: true)
      draw_screen_3d(list, layout, pipeline, bytes, [@depth_3d, nil, @ssao_3d])
    end

    # A full-screen triangle with the block in `b1` and *textures* by `t`
    # register, all sampled nearest.
    private def draw_screen_3d(list : DX::GraphicsCommandList, layout : RootLayout, pipeline : DX::PipelineState,
                               bytes : Bytes, textures : Array(Texture?)) : Nil
      list.set_graphics_root_signature(layout.signature)
      list.set_pipeline_state(pipeline)
      list.set_primitive_topology(DX::PrimitiveTopology::Trianglelist)
      bind_constants(list, layout, 1, bytes)
      bind_textures(list, layout, textures)
      bind_samplers(list, layout, {} of Int32 => SamplerKey)
      list.draw_instanced(3)
    end

    private def screen_pipeline_3d(layout : RootLayout, vertex_entry, fragment_entry, format : DX::Format, samples : Int32,
                                   *, blend : Bool) : DX::PipelineState
      vertex = ShaderCache.compile(vertex_entry.hlsl, "vs_5_1")
      fragment = ShaderCache.compile(fragment_entry.hlsl, "ps_5_1")
      desc = DX::GraphicsPipelineDesc.new(layout.signature, vertex, fragment)
      desc.blend = DX.blend_desc(blend ? DX.premultiplied_blend_target : DX.opaque_blend_target)
      desc.rasterizer = DX.rasterizer_desc(multisample: samples > 1)
      desc.render_target_formats = [format]
      desc.sample_count = samples
      @native.create_graphics_pipeline_state(desc)
    end

    private def close_3d
      [@depth_3d, @scene_depth_3d, @ssao_3d, @msaa_color_3d, @msaa_depth_3d].each { |texture| texture.try &.close }
      @depth_3d = @scene_depth_3d = @ssao_3d = @msaa_color_3d = @msaa_depth_3d = nil
      @msaa_key_3d = nil
      @zero_vertices_3d.try &.close
      @zero_vertices_3d = nil
      @pipelines_3d.each_value(&.release)
      @pipelines_3d.clear
      @edge_pipelines_3d.each_value(&.release)
      @edge_pipelines_3d.clear
      @ssao_blur_pipelines_3d.each_value(&.release)
      @ssao_blur_pipelines_3d.clear
      @ssao_raw_pipeline_3d.try &.release
      @ssao_raw_pipeline_3d = nil
      @resolve_depth_pipeline_3d.try &.release
      @resolve_depth_pipeline_3d = nil
    end
  end
end
