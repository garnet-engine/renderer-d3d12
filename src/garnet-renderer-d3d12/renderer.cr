module Garnet::D3D12
  class NativeTexture
    getter device : Execution::Device
    getter handle : Execution::Texture
    getter info : Graphics::ImageInfo
    # :nodoc:
    # The `Graphics::StreamingTexture` revision this texture holds.
    property stream_revision = 0_u64

    def initialize(@device, @handle, @info)
    end

    # Number of mip levels allocated: 1, or the full chain for textures
    # created with `mipmaps: true`.
    def levels : Int32
      handle.levels
    end
  end

  class TextureSource < Graphics::NativeTextureSource
    getter native : NativeTexture

    def initialize(@native)
    end
  end

  private class DynamicTextureSource < TextureSource
  end

  # Owner-thread API backed by a multi-frame submission ring (`FRAMES_IN_FLIGHT`).
  class Renderer
    include Graphics::DynamicTextures(DynamicTextureSource)
    include Graphics::DrawingRenderer
    include Graphics::ResidentCache

    private def maintain_render_storage : Nil
      trim_resident_storage
      # Without a surface there is no present: each outermost render is a frame.
      end_gpu_frame unless @device.presents?
    end

    private def finish_cache_release : Nil
      nil
    end

    private def discard_cached_buffer(handle) : Nil
      handle.close
      nil
    end

    private def release_cached_texture(native : NativeTexture) : Nil
      native.handle.close
      nil
    end

    private class CacheEntry(T)
      getter source : WeakRef(T)
      getter handle : Execution::Buffer

      def initialize(value : T, @handle)
        @source = WeakRef(T).new(value)
      end
    end

    private class TextureEntry
      getter source : WeakRef(Graphics::TextureResource)
      getter native : NativeTexture

      def initialize(resource : Graphics::TextureResource, @native)
        @source = WeakRef.new(resource)
      end
    end

    @device : Execution::Device
    @textures = {} of UInt64 => TextureEntry
    @floats = {} of UInt64 => CacheEntry(Graphics::Stream(Float32))
    @indices = {} of UInt64 => CacheEntry(Graphics::Stream(UInt32))
    @storage_buffers = {} of UInt64 => Tuple(WeakRef(Graphics::StorageBuffer), Execution::StorageBuffer)
    @storage_images = {} of UInt64 => Tuple(WeakRef(Graphics::StorageImage), Execution::StorageTexture)
    DEFAULT_TINT = Graphics::VertexTint.new([0xffffffff_u32])
    @closed = false
    @owner = Thread.current

    def initialize
      @device = Execution::Device.new
    end

    def features : Graphics::RendererFeatures
      check
      Graphics::RendererFeatures.modern
    end

    def dispatch_compute(pass : Graphics::ComputePass) : Nil
      check
      bindings = Array(Tuple(Int32, Execution::Device::ComputeResource)).new(pass.bindings.size)
      pass.bindings.each do |binding|
        resolved : Execution::Device::ComputeResource = case resource = binding.resource
        in Bytes
          resource
        in Graphics::StorageBuffer
          prepare_storage_buffer(resource)
        in Graphics::StorageImage
          prepare_storage_image(resource)
        in Graphics::Texture
          prepare(resource).handle
        end
        bindings << {binding.binding, resolved}
      end
      @device.dispatch_compute(pass.shader, bindings, {pass.groups_x, pass.groups_y, pass.groups_z})
    end

    def readback_storage(buffer : Graphics::StorageBuffer) : Bytes
      check
      @device.read_storage_buffer(prepare_storage_buffer(buffer), buffer.byte_size)
    end

    private def prepare_storage_buffer(buffer : Graphics::StorageBuffer) : Execution::StorageBuffer
      key = buffer.object_id
      if entry = @storage_buffers[key]?
        if entry[0].value.try(&.same?(buffer))
          return entry[1]
        end
        entry[1].close
        @storage_buffers.delete(key)
      end
      native = @device.make_storage_buffer(buffer.byte_size, buffer.bytes)
      @storage_buffers[key] = {WeakRef.new(buffer), native}
      native
    end

    private def prepare_storage_image(image : Graphics::StorageImage) : Execution::StorageTexture
      key = image.object_id
      if entry = @storage_images[key]?
        if entry[0].value.try(&.same?(image))
          return entry[1]
        end
        entry[1].texture.close
        @storage_images.delete(key)
      end
      native = @device.make_storage_image(image.width, image.height, image.format)
      @storage_images[key] = {WeakRef.new(image), native}
      native
    end

    # The adapter's name, such as "Microsoft Basic Render Driver" on WARP.
    def device_name : String
      check
      @device.device_name
    end

    # Whether the device runs on WARP, Direct3D 12's software rasteriser
    # (chosen with `GARNET_D3D12_WARP=1` or when no hardware adapter exists).
    def warp? : Bool
      check
      @device.warp?
    end

    # The Direct3D 12 device, for creating a swapchain presenter on it.
    def device : ::D3D12::Device
      check
      @device.native
    end

    # The direct queue the renderer submits to; a presenter's swapchain
    # must present through it.
    def queue : ::D3D12::CommandQueue
      check
      @device.queue
    end

    @vsync = true

    # Attaches the swapchain `#present` draws into (created on `#device`
    # and `#queue`), or detaches it with `nil`. The renderer does not own
    # it: close it after detaching, before closing the renderer.
    def presentation=(presentation : Presentation?) : Presentation?
      check
      presentation.try &.vsync = @vsync
      @device.presentation = presentation
    end

    # The attached swapchain, if any.
    def presentation? : Presentation?
      @device.presentation?
    end

    # Whether `#present` waits for vertical blank. Applies to the attached
    # swapchain and to one attached later.
    def vsync? : Bool
      @vsync
    end

    # :ditto:
    def vsync=(value : Bool) : Bool
      @vsync = value
      @device.presentation?.try &.vsync = value
      value
    end

    # Draws *texture* stretched over the attached swapchain's
    # *width* × *height* back buffer and presents it.
    def present(texture : Graphics::Texture, width : Int32, height : Int32)
      present(texture, width, height) { }
    end

    # Like `#present`, yielding the command list after drawing while the
    # back buffer is still a render target, so the caller can record a
    # capture of it (see platform-glfw-d3d12's `D3D12Presenter#capture`).
    def present(texture : Graphics::Texture, width : Int32, height : Int32, & : ::D3D12::GraphicsCommandList ->)
      check
      # Presentation waits for the queue to go idle, so explicit releases
      # from the previous frame are safe to free afterwards.
      release_cycle { render_scope { @device.present(prepare(texture).handle, width, height) { |list| yield list } } }
      end_gpu_frame
      auto_collect
    end

    def cached_texture_count : Int32
      @textures.size
    end

    def cached_stream_count : Int32
      @floats.size + @indices.size
    end

    def prepare(texture : Graphics::Texture) : NativeTexture
      check
      resource = texture.resource
      if source = resource.source.as?(Graphics::NativeTextureSource)
        return prepare_source(source, resource)
      end
      if entry = @textures[Graphics.cache_key(resource)]?
        if entry.source.value.try(&.same?(resource))
          cache_texture(resource)
          return entry.native
        end
        @textures.delete(Graphics.cache_key(resource))
        resource_residency.remove({0_u8, Graphics.cache_key(resource)})
      end
      native = prepare_source(resource.source, resource)
      @textures[Graphics.cache_key(resource)] = TextureEntry.new(resource, native)
      cache_texture(resource)
      native
    end

    def texture(native : NativeTexture) : Graphics::Texture
      check_native(native)
      Graphics::Texture.new(Graphics::TextureResource.new(native.info, TextureSource.new(native)))
    end

    # Allocates a writable RGBA8 texture owned by this renderer. Upload before sampling.
    def dynamic_texture(width : Int32, height : Int32, *, color_space = Graphics::ColorSpace::SRGB,
                        alpha_mode = Graphics::AlphaMode::Straight) : Graphics::Texture
      check
      info = Graphics::ImageInfo.new(width, height, color_space: color_space, alpha_mode: alpha_mode)
      handle = @device.dynamic_texture(width, height, color_space.srgb?)
      Graphics::Texture.new(Graphics::TextureResource.new(info, DynamicTextureSource.new(track(handle, info))))
    end

    private def copy_dynamic(native : NativeTexture) : NativeTexture
      track(@device.copy_dynamic(native.handle, native.info.color_space.srgb?), native.info)
    end

    # Replaces RGBA8 pixels in a top-left-origin rectangle without changing the texture.
    # *stride* is the source row pitch in bytes. Padding after the final row is optional.
    def update_texture(texture : Graphics::Texture, pixels : Bytes, *, x : Int32 = 0, y : Int32 = 0,
                       width : Int32 = texture.width, height : Int32 = texture.height, stride : Int32? = nil) : Nil
      native = dynamic_native(texture)
      upload = Graphics::PixelUpload.new(native.info, pixels, x, y, width, height, stride)
      @device.update_texture(native.handle, upload.packed, x, y, width, height)
    end

    def render(draws : Enumerable(Graphics::Draw), target : Graphics::RenderTarget) : Graphics::Texture
      check
      render_scope { render_into(draws, target, nil) }
    end

    private def supports_drawing_scissor? : Bool
      true
    end

    @prepared_2d = [] of Tuple(Graphics::Draw, Execution::Buffer, Execution::Buffer, Execution::Buffer, NativeTexture, NativeTexture?, NativeTexture, NativeTexture?)

    private def render_into(draws : Enumerable(Graphics::Draw), target : Graphics::RenderTarget, destination : Graphics::Texture?) : Graphics::Texture
      check
      # Finish source reads and uploads before starting the render pass. Retain
      # native wrappers until encoding completes, even for temporary draw input.
      prepared = @prepared_2d
      prepared.clear
      draws.each do |draw|
        prepared << {draw, upload(draw.mesh.positions, @floats), upload(draw.mesh.uvs, @floats),
                     upload(draw.mesh.indices, @indices), prepare(draw.material.region.texture),
                     draw.material.secondary_texture.try { |texture| prepare(texture) },
                     prepare((draw.mesh.vertex_tint || DEFAULT_TINT).texture),
                     draw.material.aux_texture.try { |texture| prepare(texture) }}
      end
      handle = nil.as(Execution::Texture?)
      begin
        handle = @device.begin_render(target.width, target.height, destination.try { |value| prepare(value).handle }, format: target.format,
          label: timing_label("2d"))
        scissor = nil.as(Graphics::DrawingScissor?)
        prepared.each do |entry|
          draw, positions, uvs, indices, native, mask_native, vertex_tint, aux_native = entry
          if (clip = draw.drawing_scissor) != scissor
            if clip
              @device.set_scissor(clip.left, clip.top, clip.right, clip.bottom)
            else
              @device.set_scissor(0, 0, target.width, target.height)
            end
            scissor = clip
          end
          material = draw.material
          uniforms = @uniforms_2d.draw(draw, native.info, mask_native.try(&.info), vertex_tint: !draw.mesh.vertex_tint.nil?)
          @device.draw(positions, uvs, indices, draw.mesh.index_count.to_u32,
            native.handle, uniforms, sampler_2d(material, native), mask_native.try(&.handle), vertex_tint: vertex_tint.handle,
            aux: aux_native.try(&.handle), blend: draw.blend,
            fragment: Graphics::Draw2DFragment.stage_for(material), params: @uniforms_2d.params,
            default_params: @uniforms_2d.default_paint_params?)
        end
        @device.end_render
        if destination
          handle = nil
          return destination
        end
        info = Graphics::ImageInfo.new(target.width, target.height, color_space: Graphics::ColorSpace::Linear,
          alpha_mode: Graphics::AlphaMode::Premultiplied, format: target.format)
        native = track(handle, info)
        handle = nil
        texture(native)
      ensure
        @prepared_2d.clear
        @device.abort_render
        handle.try(&.close) unless destination
      end
    end

    def readback(texture : Graphics::Texture) : Graphics::Image
      raise ArgumentError.new("Tone map before RGBA8 readback") unless texture.resource.info.format.rgba8?
      native = prepare(texture)
      info = native.info
      bytes = @device.readback(native.handle)
      Graphics::Image.new(info.width, info.height, bytes, color_space: info.color_space, alpha_mode: info.alpha_mode)
    end

    def collect
      check
      @textures.reject! do |key, entry|
        dead = entry.source.value.nil?
        resource_residency.remove({0_u8, key}) if dead
        dead
      end
      @device.collect
      collect_streams(@floats, 1_u8)
      collect_streams(@indices, 2_u8)
      @storage_buffers.reject! do |_, entry|
        dead = entry[0].value.nil?
        entry[1].close if dead
        dead
      end
      @storage_images.reject! do |_, entry|
        dead = entry[0].value.nil?
        entry[1].texture.close if dead
        dead
      end
      trim_resident_storage
    end

    def evict
      check
      clear_transient_targets
      @textures.clear
      @storage_buffers.each_value(&.[1].close)
      @storage_buffers.clear
      @storage_images.each_value(&.[1].texture.close)
      @storage_images.clear
      @device.collect
      delete_streams(@floats)
      delete_streams(@indices)
      resource_residency.clear
    end

    private def destroy_transient(texture : Graphics::Texture) : Nil
      prepare(texture).handle.close
      nil
    end

    # Reports whether `#close` has run.
    def closed? : Bool
      @closed
    end

    # This renderer's per-pass GPU timings, or `nil` when the direct queue
    # has no timestamp frequency. While enabled, each pass writes a pair of
    # timestamp queries into a heap ring-buffered over
    # `Execution::GpuTimer::FRAMES` frames; a frame ends at `#present` (or,
    # without an attached swapchain, when an outermost render returns) and
    # its milliseconds are published then. Passes are named `shadow`,
    # `reflection`, `scene`, `ssao`, `edges`, `outline` and `2d`.
    def gpu_timings : Graphics::GPUTimings?
      check
      return unless @device.timestamps?
      @gpu_timings ||= Graphics::GPUTimings.new
    end

    @gpu_timings : Graphics::GPUTimings?
    # The name a nested pass is timed under, overriding its default (`2d`
    # passes that build a shadow atlas or an outline count as those).
    @pass_label : String?

    # The name a pass with *default* name is timed under, or `nil` while
    # timings are off.
    private def timing_label(default : String) : String?
      return unless @gpu_timings.try(&.enabled?)
      @pass_label || default
    end

    # The name a 3D *frame*'s mesh passes are timed under.
    private def timing_label_3d(frame : Graphics::Frame3D) : String?
      return unless @gpu_timings.try(&.enabled?)
      if label = frame.profile_label
        return label
      end
      case frame.output
      in .depth?            then "shadow"
      in .mask?             then "outline"
      in .velocity?         then "velocity"
      in .normal_roughness? then "normal_roughness"
      in .color?            then frame.clip_plane ? "reflection" : "scene"
      end
    end

    private def labelled(label : String, &)
      previous = @pass_label
      @pass_label = label
      begin
        yield
      ensure
        @pass_label = previous
      end
    end

    private def render_shadow_3d(shadow : Graphics::Shadow3D) : Graphics::Texture
      labelled("shadow") { super }
    end

    private def outline_3d(image : Graphics::Texture, mask : Graphics::Texture, target : Graphics::RenderTarget,
                           style : Graphics::Outline3D, *, scratch : Bool = false) : Graphics::Texture
      labelled("outline") { super }
    end

    # Ends a GPU timing frame: publishes every frame whose timestamps are
    # back, or frees the queries once timings are turned off.
    private def end_gpu_frame : Nil
      timings = @gpu_timings || return
      if timings.enabled?
        @device.end_timing_frame { |passes| timings.publish(passes) }
      elsif @device.timing?
        @device.stop_timing
        timings.clear
      end
    end

    # Releases the renderer's GPU resources on its owner thread. Repeated
    # calls have no effect; later rendering raises `Graphics::ClosedError`.
    # Detach and close a presenter first.
    def close
      return if @closed
      drop_releases
      evict
      @device.close
      @closed = true
    end

    # Direct3D maps clip depth to [0, w]; its NDC y runs up, as in OpenGL and Metal.
    @uniforms_2d = Graphics::Draw2DUniforms.new(zero_to_one_depth: true)

    private def check
      raise Graphics::ClosedError.new("Renderer is closed") if @closed
      raise Graphics::Error.new("Renderer used outside owner thread") unless Thread.current == @owner
    end

    private def check_native(native : NativeTexture)
      check
      if !native.device.same?(@device) || native.device.closed?
        raise Graphics::IncompatibleDevice.new("Texture belongs to another or closed device")
      end
    end

    # The highest sampler anisotropy (16 on every Direct3D 12 device);
    # `Sampler3D#anisotropy` and
    # `Sampler#anisotropy` are clamped to it.
    def max_anisotropy : Int32
      @device.max_anisotropy.to_i
    end

    # Whether the wireframe debug view rasterizes triangle edges as lines.
    # Always true: Direct3D 12 supports `D3D12_FILL_MODE_WIREFRAME` everywhere.
    def wireframe_lines? : Bool
      check
      @device.wireframe_3d?
    end

    # :nodoc:
    # Forces CPU mipmap generation with `Graphics::MipChain` when true;
    # defaults to false (GPU-generated mipmaps).
    def cpu_mipmaps=(value : Bool) : Bool
      @device.cpu_mipmaps = value
    end

    # The 2D sampler a draw uses: mip filtering and anisotropy only on a
    # mipmapped texture, and never for image patterns, which address texels
    # themselves.
    private def sampler_2d(material : Graphics::Material, native : NativeTexture) : Graphics::Sampler
      sampler = material.sampler
      return sampler if native.levels > 1 && !material.pattern
      sampler.mip.none? && sampler.anisotropy == 1 ? sampler : Graphics::Sampler.new(sampler.filter)
    end

    private def track(handle : Execution::Texture, info : Graphics::ImageInfo) : NativeTexture
      native = NativeTexture.new(@device, handle, info)
      native
    end

    private def prepare_source(source : Graphics::NativeTextureSource, resource) : NativeTexture
      raise Graphics::IncompatibleDevice.new("No native texture import path for this source")
    end

    private def prepare_source(source : Graphics::StorageImageSource, resource) : NativeTexture
      NativeTexture.new(@device, prepare_storage_image(source.image).texture, resource.info)
    end

    # Allocates (once, cached like decoded textures) and refreshes the GPU
    # copy of a `Graphics::StreamingTexture`.
    private def prepare_source(source : Graphics::StreamingSource, resource) : NativeTexture
      key = Graphics.cache_key(resource)
      entry = @textures[key]?
      info = resource.info
      native = if entry && entry.source.value.try(&.same?(resource))
                 entry.native
               else
                 created = track(@device.dynamic_texture(info.width, info.height, info.color_space.srgb?, resource.mip_levels), info)
                 @textures[key] = TextureEntry.new(resource, created)
                 created
               end
      cache_texture(resource)
      # Only the rectangles published since this copy (or the whole frame).
      native.stream_revision = source.stream.upload_since(native.stream_revision) do |pixels, rect|
        packed = Graphics::PixelUpload.region(info, pixels, rect).packed
        @device.update_texture(native.handle, packed, rect.x, rect.y, rect.width, rect.height, info.color_space.srgb?)
      end
      native
    end

    private def prepare_source(source : TextureSource, resource) : NativeTexture
      check_native(source.native)
      raise ArgumentError.new("Native texture metadata mismatch") unless source.native.info == resource.info
      source.native
    end

    # Whether this device samples *format* natively. Textures in other
    # formats are decoded to RGBA8 on the CPU when prepared.
    def supports?(format : Graphics::TextureFormat) : Bool
      check
      @device.supports?(format)
    end

    private def prepare_source(source : Content::Source, resource) : NativeTexture
      return prepare_levels(resource) if resource.layout
      decoder = resource.decoder || raise ArgumentError.new("Byte content requires an image decoder")
      image = source.open { |io| decoder.decode(io) }
      info = Graphics::ImageInfo.new(image.width, image.height, image.row_stride, image.color_space, image.alpha_mode)
      raise Content::ChangedSource.new("Decoded image metadata changed") unless info == resource.info
      payload = image.pixels.to_a
      bytes = Bytes.new(image.width * image.height * 4)
      image.height.times do |y|
        (image.width * 4).times { |x| bytes[y * image.width * 4 + x] = payload[y * image.row_stride + x] }
      end
      handle = @device.upload_texture(image.width, image.height, image.color_space.srgb?, bytes, resource.mip_levels)
      track(handle, info)
    end

    # Uploads a precomputed texture's stored levels (block-compressed or
    # half-float), decoding them to RGBA8 first when the device lacks the
    # format.
    private def prepare_levels(resource : Graphics::TextureResource) : NativeTexture
      info = resource.info
      data = Graphics.upload_data(resource) { |format| @device.uploadable?(format, info.width, info.height) }
      handle = @device.upload_levels(data.format, resource.info.color_space.srgb?, data.width, data.height, data.levels)
      track(handle, resource.info)
    end

    private def upload(stream : Graphics::Stream(T), cache) : Execution::Buffer forall T
      key = Graphics.cache_key(stream)
      if entry = cache[key]?
        if entry.source.value.try(&.same?(stream))
          cache_stream(stream)
          return entry.handle
        end
        entry.handle.close
        cache.delete(key)
        forget_stream(stream)
      end
      data = stream.to_a
      staging = IO::Memory.new
      data.each { |value| staging.write_bytes(value, IO::ByteFormat::SystemEndian) }
      bytes = staging.to_slice
      handle = @device.upload_buffer(bytes)
      cache[key] = CacheEntry(Graphics::Stream(T)).new(stream, handle)
      cache_stream(stream)
      handle
    end

    private def collect_streams(cache, kind : UInt8)
      cache.reject! do |key, entry|
        dead = entry.source.value.nil?
        resource_residency.remove({kind, key}) if dead
        entry.handle.close if dead
        dead
      end
    end

    private def delete_streams(cache)
      cache.each_value(&.handle.close)
      cache.clear
    end
  end
end
