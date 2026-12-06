module Garnet::D3D12
  class Renderer
    @uniforms_3d = Graphics::Mesh3DUniforms.new

    private def render_scene_3d(frame : Graphics::Frame3D) : Graphics::Texture
      check
      render_scope do
        shadow = frame.shadow
        shadow_image, bound, cascades = shadow_inputs_3d(frame)
        shadow_texture = prepare(shadow_image)
        edges = frame.edges if frame.output.color?
        ssao = frame.ssao if frame.output.color?
        batches = Graphics::DrawBatch3D.collect(resolve_draws_3d(frame),
          max_instances: Graphics::DrawBatch3D::STORAGE_MAX_INSTANCES)
        needs_scene_depth = frame.output.color? && batches.any?(&.draw.material.reads_scene_depth?)
        inv_vp = needs_scene_depth ? frame.inverse_view_projection : (frame.view_projection.inverse? || Garnet::Math::Mat4.identity)
        phases = (edges || ssao || needs_scene_depth) ? Graphics::DrawBatch3D.edge_phases(batches) : {batches, [] of Graphics::DrawBatch3D}
        split = phases[0].size
        lighting = frame.environment.uniforms(frame.eye)
        refl_probe = frame.active_reflection_probe
        specular = prepare(frame.environment.specular_environment.try(&.texture) || Graphics::Drawing.white)
        refl_probe_tex = prepare(refl_probe.try(&.environment) || Graphics::Drawing.white)
        extra_tex = frame.environment.extra_lights_texture
        extra_count = frame.environment.extra_light_count
        cluster_texture = prepare(extra_tex || Graphics::Drawing.white)
        grid = frame.cluster_grid
        cluster_grid_tex = prepare(
          (extra_count > 0 && grid && grid.light_count > 0) ? grid.atlas_texture : Graphics::Drawing.white
        )
        probe_texture = prepare(frame.probe_volume.try(&.atlas_texture) || Graphics::Drawing.white)
        packer = @uniforms_3d.frame(view_projection: frame.view_projection, environment: lighting,
          probe: frame.environment.diffuse_probe_uniforms, spots: frame.environment.spot_uniforms, bound_shadows: bound,
          cascade_shadows: cascades, scene_env: frame.environment.scene_uniforms,
          shadow_view: shadow.try(&.shader_transform) || Garnet::Math::Mat4.identity,
          shadow: StaticArray[shadow.try(&.bias) || 0_f32, shadow.try(&.strength) || 0_f32, frame.output.value.to_f32, shadow.try(&.shader_mode) || 0_f32],
          clip_plane: frame.clip_plane_uniform, inverse_view_projection: inv_vp, shadow_bottom_up: false,
          debug_view: frame.debug_view, previous_view_projection: frame.previous_view_projection,
          probe_volume: frame.probe_volume, extra_light_count: extra_count, reflection_probe: refl_probe,
          cluster_grid: frame.cluster_grid)
        debug = Execution::Device::DebugMode3D.for(frame.debug_view)
        target = frame.target
        draws = (phases[0] + phases[1]).map do |batch|
          draw = batch.draw
          mesh = draw.mesh
          material = draw.material
          skin = draw.skin
          streams = StaticArray[upload(mesh.positions, @floats).as(Execution::Buffer?), mesh.uvs.try { |data| upload(data, @floats) },
            mesh.normals.try { |data| upload(data, @floats) }, skin.try { |pose| upload(pose.binding.joints, @floats) },
            skin.try { |pose| upload(pose.binding.weights, @floats) }, mesh.colors.try { |data| upload(data, @floats) },
            mesh.uv_set(1).try { |data| upload(data, @floats) }, mesh.uv_set(2).try { |data| upload(data, @floats) },
            mesh.uv_set(3).try { |data| upload(data, @floats) }, mesh.tangents.try { |data| upload(data, @floats) }]
          texture = prepare(material.texture || Graphics::Drawing.white)
          map_flags = StaticArray(Float32, 4).new { |index| material.physical_maps[index] ? 1_f32 : 0_f32 }
          use_instance_buffer = batch.size > Graphics::DrawBatch3D::MAX_INSTANCES
          block = packer.draw(batch, uvs: !mesh.uvs.nil?, uv_sets: mesh.uv_set_count, normals: !mesh.normals.nil?, colors: !mesh.colors.nil?,
            premultiplied: texture.info.alpha_mode.premultiplied?, base_bottom_up: false, map_flags: map_flags,
            outline: StaticArray[frame.outline_pixels(material), 2_f32 / target.width, 2_f32 / target.height, material.outline_distance],
            scene_depth_params: StaticArray[1_f32 / target.width, 1_f32 / target.height, material.soft_depth, -1_f32],
            tangents: !mesh.tangents.nil?, instance_buffer: use_instance_buffer).dup
          # Debug views draw every batch with the built-in program.
          program = frame.output.color? && frame.debug_view.lit? ? material.program : nil
          vertex = frame.output.color? && frame.debug_view.lit? ? material.vertex : nil
          parameters = (program || vertex) && material.parameters.try(&.bytes)
          maps = material.physical_maps.map { |map| {prepare(map.try(&.texture) || Graphics::Drawing.white).handle,
                                                     map.try(&.sampler) || Graphics::Sampler3D.new} }.to_a
          morph_tex = mesh.morph_atlas_texture.try { |atlas| prepare(atlas).handle }
          instance_bytes = use_instance_buffer ? batch.pack_instance_matrices : nil
          {batch, block, parameters, streams, upload(mesh.indices, @indices), texture, maps, program, vertex, morph_tex, instance_bytes}
        end
        @device.zero_vertices_3d(draws.max_of? { |entry| {entry[0].draw.mesh.vertex_count, entry[0].size * 4}.max } || 1)
        samples = @device.supported_msaa_3d(frame.msaa, reads_depth: !edges.nil? || !ssao.nil? || needs_scene_depth)
        handle = @device.render_3d(frame, edges: !edges.nil?, ssao: !ssao.nil?, scene_depth: needs_scene_depth,
          samples: samples, label: timing_label_3d(frame)) do |list, phase|
          if phase == 3
            block = (ssao || raise Graphics::Error.new("SSAO phase without SSAO")).uniforms(frame.inverse_view_projection, frame.eye, frame.target.width, frame.target.height, -1_f32)
            @device.draw_ssao_raw_3d(list, block.bytes)
            next
          end
          if phase == 1
            if style = ssao
              block = style.uniforms(frame.inverse_view_projection, frame.eye, frame.target.width, frame.target.height, -1_f32)
              @device.draw_ssao_blur_3d(list, frame.target.format, block.bytes, samples)
            end
            next
          end
          if phase == 4
            if style = edges
              block = style.uniforms(frame.inverse_view_projection, frame.eye, frame.outline_scale,
                frame.target.width, frame.target.height, -1_f32)
              @device.draw_edges_3d(list, frame.target.format, block.bytes, samples)
            end
            next
          end
          draws.each_with_index do |(batch, block, parameters, streams, indices, texture, maps, program, vertex, morph_tex, instance_bytes), index|
            next if (phase == 0) != (index < split)
            lightmap_texture = nil
            lightmap_sampler = Graphics::Sampler3D.new
            if baked = batch.draw.material.lightmap
              lightmap_texture = prepare(baked.texture).handle
              lightmap_sampler = baked.sampler
            end
            @device.draw_3d(list, batch, block, parameters, streams, indices, texture.handle,
              shadow_texture.handle, specular.handle, maps, lightmap_texture, lightmap_sampler, frame.target.format, program, flip_cull: frame.flip_cull?, samples: samples,
              debug: debug, probe_volume: probe_texture.handle, cluster_data: cluster_texture.handle, vertex: vertex,
              morph_targets: morph_tex, reflection_probe: refl_probe_tex.handle, cluster_grid: cluster_grid_tex.handle,
              instance_matrices: instance_bytes)
          end
        end
        info = Graphics::ImageInfo.new(target.width, target.height, color_space: Graphics::ColorSpace::Linear,
          alpha_mode: Graphics::AlphaMode::Premultiplied, format: target.format)
        texture(track(handle, info))
      end
    end
  end
end
