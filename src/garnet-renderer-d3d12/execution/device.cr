module Garnet::D3D12::Execution
  # Owns a Direct3D 12 device, its direct queue and the one command list
  # the renderer records into. Every submission completes before the call
  # that made it returns, so staging memory, descriptors and released
  # resources are safe to reuse afterwards.
  class Device
    getter? closed = false
    getter native : DX::Device
    getter queue : DX::CommandQueue
    getter device_name : String
    # Whether the device runs on WARP, the software rasteriser.
    getter? warp : Bool
    getter max_anisotropy = 16_f32
    # :nodoc:
    # Mip chains are always built on the CPU with `Graphics::MipChain`
    # (Direct3D 12 has no blits); kept for API parity with the Vulkan renderer.
    property? cpu_mipmaps = true

    @allocator : DX::CommandAllocator
    @list : DX::GraphicsCommandList
    @fence : DX::Fence
    @event : DX::Event
    @fence_value = 0_u64
    @recording = false
    @owner = Thread.current
    # Objects released once the submission being recorded completes.
    @retired = [] of DX::COMObject
    # Resource states changed while recording, restored if it is abandoned.
    @state_log = [] of Tuple(Texture, DX::ResourceStates)
    @srv_heap : CPUDescriptors
    @rtv_heap : CPUDescriptors
    @dsv_heap : CPUDescriptors
    @ring : DescriptorRing
    @samplers : SamplerHeap?
    @uploads : UploadArena
    @null_srv : Int32
    @layouts = {} of Symbol => RootLayout
    # 2D pipelines by format, fragment stage and blend mode, all over
    # `layout_2d`, built on first use.
    @pipelines_2d = {} of Tuple(Graphics::ColorFormat, Graphics::Draw2DFragment, Graphics::DirectBlend) => DX::PipelineState
    @texture_formats = Set(Graphics::TextureFormat).new
    # The active 2D pass: its output, format and timing.
    @active_output : Texture?
    @active_format = Graphics::ColorFormat::RGBA8
    @timed_2d : Tuple(String, Int32)?

    def initialize
      debug = ENV["GARNET_D3D12_DEBUG"]? == "1"
      DX.enable_debug_layer if debug
      factory = DX::Factory.create(debug)
      begin
        adapter = factory.default_adapter
        begin
          description = adapter.desc
          @device_name = description.name
          @warp = description.software?
          @native = DX::Device.create(adapter)
        ensure
          adapter.release
        end
      ensure
        factory.release
      end
      @queue = @native.create_command_queue
      @allocator = @native.create_command_allocator
      @list = @native.create_command_list(@allocator)
      @list.close
      @fence = @native.create_fence
      @event = DX::Event.new
      @srv_heap = CPUDescriptors.new(@native, DX::DescriptorHeapType::CbvSrvUav)
      @rtv_heap = CPUDescriptors.new(@native, DX::DescriptorHeapType::Rtv)
      @dsv_heap = CPUDescriptors.new(@native, DX::DescriptorHeapType::Dsv)
      @ring = DescriptorRing.new(@native)
      @uploads = UploadArena.new(@native)
      @null_srv = @srv_heap.allocate
      @native.create_shader_resource_view(nil, @srv_heap.handle(@null_srv), srv_desc(DX::Format::R8G8B8A8Unorm, 1))
      @samplers = SamplerHeap.new(self)
      @texture_formats = detect_texture_formats
      @timestamp_frequency = @queue.timestamp_frequency
    end

    private def samplers : SamplerHeap
      @samplers || raise Graphics::ClosedError.new("Direct3D 12 device is closed")
    end

    # The precomputed formats this device samples with linear filtering,
    # in both their UNORM and sRGB variants.
    private def detect_texture_formats : Set(Graphics::TextureFormat)
      formats = Set(Graphics::TextureFormat).new
      required = DX::FormatSupport1::Texture2D | DX::FormatSupport1::ShaderSample
      Graphics::TextureFormat.each do |format|
        variants = {false, true}.compact_map { |srgb| Device.native_format(format, srgb) }.uniq!
        next if variants.size == 0
        formats << format if variants.all? { |variant| @native.format_support(variant)[0] & required == required }
      end
      formats
    end

    # The DXGI format of *format* (sRGB per *srgb* where it has an sRGB
    # variant), or `nil` when Direct3D 12 has none (ASTC).
    def self.native_format(format : Graphics::TextureFormat, srgb : Bool) : DX::Format?
      linear, encoded = NATIVE_FORMATS[format]? || return
      srgb ? encoded : linear
    end

    # The linear and sRGB DXGI formats of each precomputed format Direct3D
    # 12 samples (formats without an sRGB variant repeat the linear one).
    NATIVE_FORMATS = {
      Graphics::TextureFormat::RGBA8   => {DX::Format::R8G8B8A8Unorm, DX::Format::R8G8B8A8UnormSrgb},
      Graphics::TextureFormat::RGBA16F => {DX::Format::R16G16B16A16Float, DX::Format::R16G16B16A16Float},
      Graphics::TextureFormat::BC1     => {DX::Format::Bc1Unorm, DX::Format::Bc1UnormSrgb},
      Graphics::TextureFormat::BC3     => {DX::Format::Bc3Unorm, DX::Format::Bc3UnormSrgb},
      Graphics::TextureFormat::BC4     => {DX::Format::Bc4Unorm, DX::Format::Bc4Unorm},
      Graphics::TextureFormat::BC5     => {DX::Format::Bc5Unorm, DX::Format::Bc5Unorm},
      Graphics::TextureFormat::BC7     => {DX::Format::Bc7Unorm, DX::Format::Bc7UnormSrgb},
    }

    # Whether the device samples *format* natively (the BCn formats and
    # RGBA16F; ASTC is decoded on the CPU).
    def supports?(format : Graphics::TextureFormat) : Bool
      @texture_formats.includes?(format)
    end

    # --- Submission -------------------------------------------------------

    # Records commands in the block, submits them and waits for the GPU.
    def command(& : DX::GraphicsCommandList ->)
      list = begin_list
      begin
        yield list
      rescue error
        abandon_list
        raise error
      end
      submit
    end

    # Whether a command list is being recorded.
    def recording? : Bool
      @recording
    end

    private def begin_list : DX::GraphicsCommandList
      check
      raise Graphics::Error.new("Direct3D 12 command list already recording") if @recording
      @allocator.reset
      @list.reset(@allocator)
      @recording = true
      bind_heaps
      @list
    end

    private def bind_heaps : Nil
      @list.set_descriptor_heaps([@ring.heap, samplers.heap])
    end

    private def submit : Nil
      @list.close
      @queue.execute(@list)
      wait_idle
    ensure
      finish_list
    end

    private def abandon_list : Nil
      @list.close rescue nil
      @state_log.reverse_each { |texture, state| texture.state = state }
      finish_list
    end

    private def finish_list : Nil
      @recording = false
      @state_log.clear
      @ring.reset
      @uploads.reset
      @retired.each(&.release)
      @retired.clear
    end

    # Waits until the queue has finished every submission, outside the
    # garbage collector's view so a collection elsewhere need not wait for
    # this thread.
    def wait_idle : Nil
      @fence_value += 1
      @queue.signal(@fence, @fence_value)
      if @fence.completed_value < @fence_value
        @fence.set_event_on_completion(@fence_value, @event)
        handle = @event.to_unsafe
        GCRuntime.blocking { LibD3D12Kernel.wait_for_single_object(handle, LibD3D12Kernel::INFINITE) }
      end
      reason = @native.device_removed_reason
      @native.check(reason, "Direct3D 12 submission") if reason < 0
    end

    # Releases *object* now, or after the submission being recorded.
    def retire(object : DX::COMObject) : Nil
      if @recording
        @retired << object
      else
        object.release
      end
    end

    # Records a transition of *texture* to *state* (no-op when it is there).
    def transition(list : DX::GraphicsCommandList, texture : Texture, state : DX::ResourceStates) : Nil
      return if texture.state == state
      @state_log << {texture, texture.state}
      list.transition(texture.handle, texture.state, state)
      texture.state = state
    end

    # --- Buffers ----------------------------------------------------------

    def upload_buffer(bytes : Bytes) : Buffer
      check
      raise ArgumentError.new("Buffer extent must be positive") if bytes.empty?
      resource = @native.create_buffer(bytes.size, DX::HeapType::Default, DX::ResourceStates::CopyDest)
      begin
        command do |list|
          staging = @uploads.write(bytes, 16)
          list.copy_buffer_region(resource, 0, staging.resource, staging.offset, bytes.size)
          list.transition(resource, DX::ResourceStates::CopyDest,
            DX::ResourceStates::VertexAndConstantBuffer | DX::ResourceStates::IndexBuffer)
        end
      rescue error
        resource.release
        raise error
      end
      Buffer.new(self, resource, bytes.size.to_u64)
    end

    # --- Textures ---------------------------------------------------------

    MAX_EXTENT = 16384
    # The `b` register every 2D fragment stage's own parameter block shares.
    PARAMS_REGISTER_2D = Graphics::Draw2DUniforms::PARAMS_BINDING

    # Creates a texture in *format* (RGBA8 by default, sRGB per *srgb*;
    # RGBA16F with *hdr*), with a shader resource view and, for a *target*,
    # render target support. It starts in *state*.
    def allocate_texture(width : Int32, height : Int32, srgb : Bool, target : Bool, *, hdr = false, levels = 1,
                         format : DX::Format? = nil, state = DX::ResourceStates::AllShaderResource) : Texture
      if width <= 0 || height <= 0 || width > MAX_EXTENT || height > MAX_EXTENT
        raise ArgumentError.new("Texture extent exceeds Direct3D 12 device/profile limit")
      end
      format ||= hdr ? DX::Format::R16G16B16A16Float : srgb && !target ? DX::Format::R8G8B8A8UnormSrgb : DX::Format::R8G8B8A8Unorm
      flags = target ? DX::ResourceFlags::AllowRenderTarget : DX::ResourceFlags::None
      clear = target ? DX.clear_color(format, 0, 0, 0, 0) : nil
      resource = @native.create_texture_2d(width, height, format, mip_levels: levels, flags: flags, initial_state: state, clear_value: clear)
      srv = @srv_heap.allocate
      @native.create_shader_resource_view(resource, @srv_heap.handle(srv), srv_desc(format, levels))
      Texture.new(self, resource, format, width, height, state, srv, levels)
    end

    # A multisampled color or depth attachment, or a single-sampled depth
    # buffer (*samples* 1) readable as `R32_FLOAT`.
    def allocate_attachment(width : Int32, height : Int32, format : DX::Format, samples : Int32, *, depth : Bool,
                            readable : Bool = true) : Texture
      flags = depth ? DX::ResourceFlags::AllowDepthStencil : DX::ResourceFlags::AllowRenderTarget
      resource_format = depth ? DX::Format::R32Typeless : format
      clear = depth ? DX.clear_depth(DX::Format::D32Float) : DX.clear_color(format, 0, 0, 0, 0)
      state = depth ? DX::ResourceStates::DepthWrite : DX::ResourceStates::RenderTarget
      resource = @native.create_texture_2d(width, height, resource_format, sample_count: samples, flags: flags,
        initial_state: state, clear_value: clear)
      srv = -1
      if readable
        srv = @srv_heap.allocate
        @native.create_shader_resource_view(resource, @srv_heap.handle(srv), srv_desc(depth ? DX::Format::R32Float : format, 1, samples))
      end
      Texture.new(self, resource, resource_format, width, height, state, srv, 1, samples)
    end

    # A single-sampled `R32_TYPELESS` texture that receives copies of the
    # depth buffer for scene-depth sampling.
    def allocate_depth_copy(width : Int32, height : Int32) : Texture
      resource = @native.create_texture_2d(width, height, DX::Format::R32Typeless, initial_state: DX::ResourceStates::AllShaderResource)
      srv = @srv_heap.allocate
      @native.create_shader_resource_view(resource, @srv_heap.handle(srv), srv_desc(DX::Format::R32Float, 1))
      Texture.new(self, resource, DX::Format::R32Typeless, width, height, DX::ResourceStates::AllShaderResource, srv)
    end

    # Frees *texture*'s views and releases it (after the current submission).
    def release_texture(texture : Texture) : Nil
      return if @closed
      @srv_heap.free(texture.srv)
      @rtv_heap.free(texture.rtv)
      @dsv_heap.free(texture.dsv)
      retire(texture.handle)
    end

    private def srv_desc(format : DX::Format, levels : Int32, samples = 1) : LibDX::ShaderResourceViewDesc
      view = LibDX::ShaderResourceViewUnion.new
      dimension = samples > 1 ? DX::SRVDimension::Texture2DMS : DX::SRVDimension::Texture2D
      view.texture_2d = LibDX::Tex2DSRV.new(most_detailed_mip: 0, mip_levels: levels.to_u32, plane_slice: 0, resource_min_lod_clamp: 0) if samples == 1
      LibDX::ShaderResourceViewDesc.new(format: format, view_dimension: dimension,
        shader_4_component_mapping: LibDX::D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING, view: view)
    end

    # The render target view of *texture*, created on first use.
    def rtv(texture : Texture) : DX::CPUDescriptorHandle
      if texture.rtv < 0
        texture.rtv = @rtv_heap.allocate
        view = LibDX::RenderTargetViewUnion.new
        if texture.samples == 1
          view.texture_2d = LibDX::Tex2DRTV.new(mip_slice: 0, plane_slice: 0)
        end
        dimension = texture.samples > 1 ? DX::RTVDimension::Texture2DMS : DX::RTVDimension::Texture2D
        desc = LibDX::RenderTargetViewDesc.new(format: texture.format, view_dimension: dimension, view: view)
        @native.create_render_target_view(texture.handle, @rtv_heap.handle(texture.rtv), desc)
      end
      @rtv_heap.handle(texture.rtv)
    end

    # The `D32_FLOAT` depth stencil view of *texture*, created on first use.
    def dsv(texture : Texture) : DX::CPUDescriptorHandle
      if texture.dsv < 0
        texture.dsv = @dsv_heap.allocate
        view = LibDX::DepthStencilViewUnion.new
        if texture.samples == 1
          view.texture_2d = LibDX::Tex2DDSV.new(mip_slice: 0)
        end
        dimension = texture.samples > 1 ? DX::DSVDimension::Texture2DMS : DX::DSVDimension::Texture2D
        desc = LibDX::DepthStencilViewDesc.new(format: DX::Format::D32Float, view_dimension: dimension, flags: DX::DSVFlags::None, view: view)
        @native.create_depth_stencil_view(texture.handle, @dsv_heap.handle(texture.dsv), desc)
      end
      @dsv_heap.handle(texture.dsv)
    end

    # Uploads level 0 and, with *levels* > 1, the rest of the chain built
    # on the CPU.
    def upload_texture(width : Int32, height : Int32, srgb : Bool, bytes : Bytes, levels = 1) : Texture
      check
      raise ArgumentError.new("Pixel extent mismatch") unless bytes.size.to_i64 == width.to_i64 * height * 4
      output = allocate_texture(width, height, srgb, target: false, levels: levels, state: DX::ResourceStates::CopyDest)
      begin
        write_levels(output, mip_chain(bytes, width, height, srgb, levels))
      rescue error
        output.close
        raise error
      end
      output
    end

    # Creates a texture in *format* (sRGB per *srgb* where the format has
    # an sRGB variant) and uploads each of *levels*, tightly packed rows of
    # texels or blocks, largest first.
    def upload_levels(format : Graphics::TextureFormat, srgb : Bool, width : Int32, height : Int32, levels : Array(Bytes)) : Texture
      check
      native = Device.native_format(format, srgb) || raise ArgumentError.new("Direct3D 12 has no #{format} format")
      output = allocate_texture(width, height, srgb, target: false, levels: levels.size, format: native, state: DX::ResourceStates::CopyDest)
      begin
        write_levels(output, levels)
      rescue error
        output.close
        raise error
      end
      output
    end

    # Whether *format* textures of *width* × *height* can be created: block
    # compressed textures need block-aligned top levels.
    def uploadable?(format : Graphics::TextureFormat, width : Int32, height : Int32) : Bool
      return false unless supports?(format)
      width % format.block_width == 0 && height % format.block_height == 0
    end

    private def mip_chain(bytes : Bytes, width : Int32, height : Int32, srgb : Bool, levels : Int32) : Array(Bytes)
      chain = [bytes]
      chain.concat(Graphics::MipChain.generate(bytes, width, height, srgb)) if levels > 1
      chain[0, levels]
    end

    # Copies tightly packed *levels* into every mip level of *texture*
    # (in `CopyDest`), leaving it shader-readable.
    private def write_levels(texture : Texture, levels : Array(Bytes)) : Nil
      footprints = @native.copyable_footprints(texture.handle.desc, 0, levels.size)
      command do |list|
        staging = @uploads.allocate(footprints.total_bytes, LibDX::D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT)
        levels.each_with_index do |level, index|
          layout = footprints.layouts[index]
          rows = footprints.row_counts[index].to_i32
          row_bytes = footprints.row_sizes[index].to_i32
          pitch = layout.footprint.row_pitch.to_i32
          raise ArgumentError.new("Mip level #{index} holds #{level.size} bytes, expected #{rows * row_bytes}") if level.size < rows * row_bytes
          rows.times do |row|
            (staging.pointer + layout.offset + row * pitch).copy_from(level.to_unsafe + row * row_bytes, row_bytes)
          end
          layout.offset += staging.offset.to_u64
          list.copy_texture_region(DX.subresource_location(texture.handle, index), DX.footprint_location(staging.resource, layout))
        end
        transition(list, texture, DX::ResourceStates::AllShaderResource)
      end
    end

    def dynamic_texture(width : Int32, height : Int32, srgb : Bool, levels = 1) : Texture
      check
      allocate_texture(width, height, srgb, target: false, levels: levels)
    end

    def copy_dynamic(texture : Texture, srgb : Bool) : Texture
      check_resource(texture)
      raise Graphics::Error.new("Texture copy during a render pass") if @active_output
      output = allocate_texture(texture.width, texture.height, srgb, target: false, state: DX::ResourceStates::CopyDest)
      begin
        command do |list|
          transition(list, texture, DX::ResourceStates::CopySource)
          list.copy_texture_region(DX.subresource_location(output.handle), DX.subresource_location(texture.handle))
          transition(list, texture, DX::ResourceStates::AllShaderResource)
          transition(list, output, DX::ResourceStates::AllShaderResource)
        end
      rescue error
        output.close
        raise error
      end
      output
    end

    def update_texture(texture : Texture, bytes : Bytes, x : Int32, y : Int32, width : Int32, height : Int32, srgb = false) : Nil
      check_resource(texture)
      raise Graphics::Error.new("Texture update during a render pass") if @active_output
      if texture.levels > 1
        # Mipmapped textures are replaced whole and regenerate their chain.
        unless x == 0 && y == 0 && width == texture.width && height == texture.height
          raise ArgumentError.new("Mipmapped textures update their whole extent")
        end
        command { |list| transition(list, texture, DX::ResourceStates::CopyDest) }
        write_levels(texture, mip_chain(bytes, width, height, srgb, texture.levels))
        return
      end
      pitch = (width * 4 + 255) // 256 * 256
      command do |list|
        staging = @uploads.allocate(pitch * height, LibDX::D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT)
        height.times do |row|
          (staging.pointer + row * pitch).copy_from(bytes.to_unsafe + row * width * 4, width * 4)
        end
        footprint = LibDX::PlacedSubresourceFootprint.new(offset: staging.offset.to_u64,
          footprint: LibDX::SubresourceFootprint.new(format: texture.format, width: width.to_u32, height: height.to_u32,
            depth: 1_u32, row_pitch: pitch.to_u32))
        transition(list, texture, DX::ResourceStates::CopyDest)
        list.copy_texture_region(DX.subresource_location(texture.handle), DX.footprint_location(staging.resource, footprint), x, y)
        transition(list, texture, DX::ResourceStates::AllShaderResource)
      end
    end

    # Tightly packed RGBA8 rows of *texture*, top row first.
    def readback(texture : Texture) : Bytes
      check_resource(texture)
      raise Graphics::Error.new("Readback during a render pass") if @active_output
      footprints = @native.copyable_footprints(texture.handle.desc)
      layout = footprints.layouts[0]
      pitch = layout.footprint.row_pitch.to_i32
      row_bytes = texture.width * 4
      buffer = @native.create_buffer(footprints.total_bytes, DX::HeapType::Readback)
      begin
        command do |list|
          transition(list, texture, DX::ResourceStates::CopySource)
          list.copy_texture_region(DX.footprint_location(buffer, layout), DX.subresource_location(texture.handle))
          transition(list, texture, DX::ResourceStates::AllShaderResource)
        end
        raw = buffer.read(pitch * (texture.height - 1) + row_bytes)
        bytes = Bytes.new(row_bytes * texture.height)
        texture.height.times { |row| bytes[row * row_bytes, row_bytes].copy_from(raw[row * pitch, row_bytes]) }
        bytes
      ensure
        buffer.release
      end
    end

    # --- Descriptor binding -----------------------------------------------

    # Copies *textures* (by `t` register; `nil` for a null view) into a
    # block of the shader-visible ring and binds it as *layout*'s table.
    def bind_textures(list : DX::GraphicsCommandList, layout : RootLayout, textures : Array(Texture?)) : Nil
      return if layout.srv_count == 0
      first = @ring.allocate(layout.srv_count)
      bind_heaps if @ring.switched?
      layout.srv_count.times do |index|
        texture = textures[index]?
        source = @srv_heap.handle(texture ? texture.srv : @null_srv)
        @native.copy_descriptors(1, @ring.heap.cpu_handle(first + index), source, DX::DescriptorHeapType::CbvSrvUav)
      end
      list.set_graphics_root_descriptor_table(layout.srv_parameter, @ring.heap.gpu_handle(first))
    end

    # Binds the sampler for each `s` register of *layout* (*keys* by register).
    def bind_samplers(list : DX::GraphicsCommandList, layout : RootLayout, keys : Hash(Int32, SamplerKey)) : Nil
      registers = layout.samplers.keys
      indices = samplers.indices(registers.map { |register| keys[register]? || NEAREST })
      bind_heaps if samplers.switched?
      registers.each_with_index do |register, position|
        list.set_graphics_root_descriptor_table(layout.samplers[register], samplers.heap.gpu_handle(indices[position]))
      end
    end

    # Uploads *bytes* as constants and binds them to *layout*'s `b` *register*.
    def bind_constants(list : DX::GraphicsCommandList, layout : RootLayout, register : Int32, bytes : Bytes) : UInt64
      address = @uploads.write(bytes).address
      list.set_graphics_root_constant_buffer_view(layout.cbvs[register], address)
      address
    end

    # Binds an already uploaded constant buffer at *address*.
    def bind_constants(list : DX::GraphicsCommandList, layout : RootLayout, register : Int32, address : UInt64) : Nil
      list.set_graphics_root_constant_buffer_view(layout.cbvs[register], address)
    end

    # The root layout of the program named *name*, built once.
    def layout(name : Symbol, & : -> Enumerable(RootLayout::Register)) : RootLayout
      @layouts[name] ||= RootLayout.new(@native, yield)
    end

    def layout_with_static_sampler(name : Symbol, registers : Enumerable(RootLayout::Register)) : RootLayout
      @layouts[name] ||= RootLayout.new(@native, registers, [DX.static_sampler(0, DX::Filter::MinMagMipPoint)])
    end

    # --- Samplers ---------------------------------------------------------

    CLAMP   = DX::TextureAddressMode::Clamp.value
    NEAREST = SamplerKey.new(DX::Filter::MinMagMipPoint.value, CLAMP, CLAMP, CLAMP, 0_f32, 1_u32, 0_f32, 0_f32)
    LINEAR  = SamplerKey.new(DX::Filter::MinMagLinearMipPoint.value, CLAMP, CLAMP, CLAMP, 0_f32, 1_u32, 0_f32, 0_f32)

    # A Direct3D 12 filter from minification, magnification and mip linearity.
    def self.filter(min : Bool, mag : Bool, mip : Bool, anisotropy : Float32) : Int32
      return DX::Filter::Anisotropic.value if anisotropy > 1
      (min ? 0x10 : 0) | (mag ? 0x4 : 0) | (mip ? 0x1 : 0)
    end

    # Clamp-to-edge sampler for 2D draws. Mip levels and anisotropy only
    # apply when the caller passes them for a mipmapped texture.
    def sampler_2d(settings : Graphics::Sampler) : SamplerKey
      return settings.filter.linear? ? LINEAR : NEAREST if settings.mip.none? && settings.anisotropy == 1
      linear = settings.filter.linear?
      anisotropy = settings.anisotropy.to_f32.clamp(1_f32, @max_anisotropy)
      SamplerKey.new(Device.filter(linear, linear, settings.mip.linear?, anisotropy), CLAMP, CLAMP, CLAMP, 0_f32,
        anisotropy.to_u32, 0_f32, settings.mip.none? ? 0_f32 : Graphics::Sampler3D::MAX_LOD)
    end

    # The sampler of a 3D material map.
    def sampler_3d(sampler : Graphics::Sampler3D) : SamplerKey
      anisotropy = sampler.anisotropy.to_f32.clamp(1_f32, @max_anisotropy)
      # Without a mip filter, level 0 only; maxLod 0.25 (rather than 0)
      # keeps the min/mag choice when the two filters differ.
      min_lod, max_lod = if sampler.mipmapped?
                           {sampler.min_lod, sampler.max_lod}
                         else
                           {0_f32, sampler.min == sampler.mag ? 0_f32 : 0.25_f32}
                         end
      SamplerKey.new(Device.filter(sampler.min.linear?, sampler.mag.linear?, sampler.mip.linear?, anisotropy),
        address_mode(sampler.wrap_u), address_mode(sampler.wrap_v), CLAMP,
        sampler.mipmapped? ? sampler.lod_bias : 0_f32, anisotropy.to_u32, min_lod, max_lod)
    end

    private def address_mode(wrap : Graphics::Wrap3D) : Int32
      case wrap
      in .clamp?  then CLAMP
      in .repeat? then DX::TextureAddressMode::Wrap.value
      in .mirror? then DX::TextureAddressMode::Mirror.value
      end
    end

    # --- 2D passes --------------------------------------------------------

    # The DXGI format of *format* color targets.
    def color_format(format : Graphics::ColorFormat) : DX::Format
      return DX::Format::R8G8B8A8Unorm unless format.hdr?
      support = @native.format_support(DX::Format::R16G16B16A16Float)[0]
      required = DX::FormatSupport1::RenderTarget | DX::FormatSupport1::Blendable | DX::FormatSupport1::ShaderSample
      raise ArgumentError.new("Direct3D 12 device lacks blendable RGBA16F targets") unless support & required == required
      DX::Format::R16G16B16A16Float
    end

    # The root signature of every 2D fragment stage: `Graphics::Shaders::Draw2D`
    # declares every register the stages use, with each stage's own
    # parameter block sharing one root constant buffer view
    # (`Graphics::Draw2DUniforms::PARAMS_BINDING`).
    private def layout_2d : RootLayout
      layout(:draw2d) { Graphics::Shaders::Draw2D::HLSL_REGISTERS }
    end

    private def pipeline_2d(format : Graphics::ColorFormat, stage : Graphics::Draw2DFragment, mode : Graphics::DirectBlend) : DX::PipelineState
      @pipelines_2d[{format, stage, mode}] ||= begin
        vertex = ShaderCache.compile(Graphics::Shaders::Draw2D::DRAW2D_VERTEX.hlsl, "vs_5_1")
        fragment = ShaderCache.compile(stage.shader.hlsl, "ps_5_1")
        desc = DX::GraphicsPipelineDesc.new(layout_2d.signature, vertex, fragment)
        desc.input_layout = [DX::InputElement.new("TEXCOORD", DX::Format::R32G32Float, 0_u32, 0_u32, 0_u32),
                             DX::InputElement.new("TEXCOORD", DX::Format::R32G32Float, 0_u32, 1_u32, 1_u32)]
        desc.blend = DX.blend_desc(blend_2d(mode))
        desc.render_target_formats = [color_format(format)]
        @native.create_graphics_pipeline_state(desc)
      end
    end

    private def blend_2d(mode : Graphics::DirectBlend) : DX::RenderTargetBlendDesc
      target = DX.premultiplied_blend_target
      target.src_blend = mode.multiply? ? DX::Blend::DestColor : DX::Blend::One
      target.dest_blend = case mode
                          when .additive? then DX::Blend::One
                          when .screen?   then DX::Blend::InvSrcColor
                          else                 DX::Blend::InvSrcAlpha
                          end
      target.dest_blend_alpha = mode.additive? ? DX::Blend::One : DX::Blend::InvSrcAlpha
      target
    end

    # Starts a 2D pass into *destination* or a new texture. With a
    # *label*, the pass is timed under that name (see `#timer`).
    def begin_render(width : Int32, height : Int32, destination : Texture? = nil, *, format = Graphics::ColorFormat::RGBA8,
                     label : String? = nil) : Texture
      check
      raise Graphics::Error.new("Render already active") if @active_output
      if destination
        check_resource(destination)
        raise ArgumentError.new("Render destination extent mismatch") unless destination.width == width && destination.height == height
      end
      output = destination || allocate_texture(width, height, false, target: true, hdr: format.hdr?)
      begin
        pipeline_2d(format, Graphics::Draw2DFragment::Draw, Graphics::DirectBlend::SourceOver)
        list = begin_list
        @active_output, @active_format = output, format
        start_timed_2d(list, label) if label
        transition(list, output, DX::ResourceStates::RenderTarget)
        list.clear_render_target_view(rtv(output), {0_f32, 0_f32, 0_f32, 0_f32})
        list.set_render_targets([rtv(output)])
        list.set_viewport(0, 0, width, height)
        list.set_scissor_rect(0, 0, width, height)
        list.set_graphics_root_signature(layout_2d.signature)
        list.set_primitive_topology(DX::PrimitiveTopology::Trianglelist)
      rescue error
        abort_render
        output.close unless destination
        raise error
      end
      output
    end

    # Encodes one 2D draw. *uniforms* is the packed
    # `Graphics::Shaders::Draw2D::Draw2D` block (`Graphics::Draw2DUniforms`),
    # *fragment* the stage that draws it (`Graphics::Draw2DFragment.for`) and
    # *params* that stage's parameter block (`Graphics::Draw2DUniforms#params`;
    # empty for a stage without one, which leaves its root view unset).
    def draw(positions : Buffer, uvs : Buffer, indices : Buffer, count : UInt32, texture : Texture, uniforms : Bytes,
             sampler : Graphics::Sampler, mask : Texture? = nil, *, vertex_tint : Texture,
             blend = Graphics::DirectBlend::SourceOver, fragment = Graphics::Draw2DFragment::Draw,
             params : Bytes = Bytes.empty)
      check
      output = @active_output || raise Graphics::Error.new("No active render pass")
      raise ArgumentError.new("Expected a #{Graphics::Shaders::Draw2D::Draw2D::SIZE}-byte Draw2D block") unless uniforms.size == Graphics::Shaders::Draw2D::Draw2D::SIZE
      [positions, uvs, indices, texture, vertex_tint].each { |resource| check_resource(resource) }
      check_resource(mask) if mask
      raise ArgumentError.new("Cannot sample the active render target") if output.same?(texture) || output.same?(mask)
      list = @list
      layout = layout_2d
      list.set_pipeline_state(pipeline_2d(@active_format, fragment, blend))
      [texture, mask, vertex_tint].each { |resource| resource.try { |value| transition(list, value, DX::ResourceStates::AllShaderResource) } }
      bind_constants(list, layout, 2, uniforms)
      bind_constants(list, layout, PARAMS_REGISTER_2D, params) unless params.empty?
      bind_textures(list, layout, [texture, mask || texture, nil, vertex_tint])
      bind_samplers(list, layout, {0 => sampler_2d(sampler), 1 => LINEAR, 3 => NEAREST})
      list.set_vertex_buffers(0, [vertex_view(positions, 8), vertex_view(uvs, 8)])
      list.set_index_buffer(index_view(indices))
      list.draw_indexed_instanced(count, 1, 0, 0, 0)
    end

    def vertex_view(buffer : Buffer, stride : Int) : DX::VertexBufferView
      DX::VertexBufferView.new(buffer_location: buffer.address, size_in_bytes: buffer.size.to_u32, stride_in_bytes: stride.to_u32)
    end

    def index_view(buffer : Buffer) : DX::IndexBufferView
      DX::IndexBufferView.new(buffer_location: buffer.address, size_in_bytes: buffer.size.to_u32, format: DX::Format::R32Uint)
    end

    def end_render
      check
      output = @active_output || raise Graphics::Error.new("No active render pass")
      transition(@list, output, DX::ResourceStates::AllShaderResource)
      finish_timed_2d(@list)
      @active_output = nil
      @timed_2d = nil
      submit
    end

    # Drops a 2D pass that failed while recording.
    def abort_render
      return if @closed
      @active_output = nil
      @timed_2d = nil
      abandon_list if @recording
    end

    private def start_timed_2d(list : DX::GraphicsCommandList, label : String) : Nil
      timer = self.timer
      first = timer.reserve(2) || return
      timer.stamp(list, first)
      @timed_2d = {label, first}
    end

    private def finish_timed_2d(list : DX::GraphicsCommandList) : Nil
      label, first = @timed_2d || return
      timer = self.timer
      timer.stamp(list, first + 1)
      timer.add(label, [{first, first + 1}])
      timer.resolve(list)
    end

    # --- Lifetime ---------------------------------------------------------

    def collect
      check
    end

    def close
      return if @closed
      check
      abort_render
      wait_idle rescue nil
      close_3d
      close_presentation
      stop_timing
      @pipelines_2d.each_value(&.release)
      @pipelines_2d.clear
      @layouts.each_value(&.close)
      @layouts.clear
      @samplers.try &.close
      @samplers = nil
      @ring.close
      @uploads.close
      @srv_heap.close
      @rtv_heap.close
      @dsv_heap.close
      @retired.each(&.release)
      @retired.clear
      @closed = true
      @event.close
      @fence.release
      @list.release
      @allocator.release
      @queue.release
      @native.release
    end

    private def check
      raise Graphics::ClosedError.new("Direct3D 12 device is closed") if @closed
      raise Graphics::Error.new("Direct3D 12 device used outside owner thread") unless Thread.current == @owner
    end

    def check_resource(resource : Resource)
      check
      if !resource.device.same?(self) || resource.closed?
        raise Graphics::IncompatibleDevice.new("Resource belongs to another or closed Direct3D 12 device")
      end
    end
  end
end
