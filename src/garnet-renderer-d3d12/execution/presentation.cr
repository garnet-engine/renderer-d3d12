module Garnet::D3D12::Execution
  class Device
    @presentation : Presentation?
    @present_pipelines = {} of DX::Format => DX::PipelineState

    # Whether a swapchain is attached.
    def presents? : Bool
      !@presentation.nil?
    end

    def presentation? : Presentation?
      @presentation
    end

    # Attaches (or with `nil`, detaches) the swapchain `#present` draws into.
    def presentation=(value : Presentation?) : Presentation?
      @presentation = value
    end

    # Draws *texture* stretched over the back buffer of a *width* ×
    # *height* swapchain with nearest sampling (encoding to sRGB when the
    # presentation's view format is sRGB), then presents it. The block runs
    # after drawing, while the back buffer is still a render target, for
    # captures.
    def present(texture : Texture, width : Int32, height : Int32, & : DX::GraphicsCommandList ->) : Nil
      check_resource(texture)
      presentation = @presentation || raise Graphics::Error.new("Device has no presentation swapchain")
      raise Graphics::Error.new("Presentation during a render pass") if @active_output
      return if width <= 0 || height <= 0
      return unless presentation.begin_frame(width, height)
      back = presentation.back_buffer
      desc = back.desc
      layout = layout_with_static_sampler(:present, InternalShaders::PRESENT_REGISTERS)
      pipeline = present_pipeline(presentation.view_format, layout)
      command(wait: true) do |list|
        transition(list, texture, DX::ResourceStates::AllShaderResource)
        list.transition(back, DX::ResourceStates::Present, DX::ResourceStates::RenderTarget)
        list.set_render_targets([presentation.render_target_view])
        list.set_viewport(0, 0, desc.width, desc.height)
        list.set_scissor_rect(0, 0, desc.width, desc.height)
        list.set_graphics_root_signature(layout.signature)
        list.set_pipeline_state(pipeline)
        list.set_primitive_topology(DX::PrimitiveTopology::Trianglelist)
        bind_textures(list, layout, [texture] of Texture?)
        list.draw_instanced(3)
        yield list
        list.transition(back, DX::ResourceStates::RenderTarget, DX::ResourceStates::Present)
      end
      presentation.present
    end

    private def present_pipeline(format : DX::Format, layout : RootLayout) : DX::PipelineState
      @present_pipelines[format] ||= begin
        vertex = ShaderCache.compile(InternalShaders::FULLSCREEN, "vs_5_1", "vs_main")
        fragment = ShaderCache.compile(InternalShaders::FULLSCREEN, "ps_5_1", "present_main")
        desc = DX::GraphicsPipelineDesc.new(layout.signature, vertex, fragment)
        desc.render_target_formats = [format]
        @native.create_graphics_pipeline_state(desc)
      end
    end

    private def close_presentation : Nil
      @present_pipelines.each_value(&.release)
      @present_pipelines.clear
      @presentation = nil
    end
  end
end
