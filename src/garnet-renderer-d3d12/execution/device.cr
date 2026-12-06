module Garnet::D3D12::Execution
  # Owns a Direct3D 12 device, its direct queue, command list and a multi-frame
  # submission ring (`FRAMES_IN_FLIGHT` slots) so submissions overlap on the GPU
  # without per-draw fence stalls. Staging arenas, shader-visible descriptors
  # and retired COM objects are reclaimed once their slot's fence completes.
  class Device
    FRAMES_IN_FLIGHT = 3

    alias ComputeResource = Bytes | StorageBuffer | Texture | StorageTexture

    private class FrameSlot
      getter allocator : DX::CommandAllocator
      getter ring : DescriptorRing
      getter uploads : UploadArena
      getter retired = [] of DX::COMObject
      getter freed_srvs = [] of Int32
      getter freed_rtvs = [] of Int32
      getter freed_dsvs = [] of Int32
      property fence_value = 0_u64

      def initialize(device : DX::Device)
        @allocator = device.create_command_allocator
        @ring = DescriptorRing.new(device)
        @uploads = UploadArena.new(device)
      end

      def reclaim(srv_heap : CPUDescriptors, rtv_heap : CPUDescriptors, dsv_heap : CPUDescriptors) : Nil
        @ring.reset
        @uploads.reset
        @retired.each(&.release)
        @retired.clear
        @freed_srvs.each { |slot| srv_heap.free(slot) }
        @freed_srvs.clear
        @freed_rtvs.each { |slot| rtv_heap.free(slot) }
        @freed_rtvs.clear
        @freed_dsvs.each { |slot| dsv_heap.free(slot) }
        @freed_dsvs.clear
      end

      def close(srv_heap : CPUDescriptors, rtv_heap : CPUDescriptors, dsv_heap : CPUDescriptors) : Nil
        reclaim(srv_heap, rtv_heap, dsv_heap)
        @ring.close
        @uploads.close
        @allocator.release
      end
    end

    getter? closed = false
    getter native : DX::Device
    getter queue : DX::CommandQueue
    getter device_name : String
    # Whether the device runs on WARP, the software rasteriser.
    getter? warp : Bool
    getter max_anisotropy = 16_f32
    # When false (the default), mip chains are generated on the GPU via
    # hardware-filtered downsample passes; set true to force `Graphics::MipChain`.
    property? cpu_mipmaps = false

    @slots : Array(FrameSlot)
    @slot_index = 0
    @list : DX::GraphicsCommandList
    @fence : DX::Fence
    @event : DX::Event
    @fence_value = 0_u64
    @recording = false
    @owner = Thread.current
    # Resource states changed while recording, restored if it is abandoned.
    @state_log = [] of Tuple(Texture, DX::ResourceStates)
    @storage_state_log = [] of Tuple(StorageBuffer, DX::ResourceStates)
    @srv_heap : CPUDescriptors
    @rtv_heap : CPUDescriptors
    @dsv_heap : CPUDescriptors
    @samplers : SamplerHeap?
    @null_srv : Int32
    @layouts = {} of Symbol => RootLayout
    # 2D pipelines by format, fragment stage and blend mode, all over
    # `layout_2d`, built on first use.
    @pipelines_2d = {} of Tuple(Graphics::ColorFormat, Graphics::Draw2DStage, Graphics::DirectBlend) => DX::PipelineState
    @downsample_pipelines = {} of DX::Format => DX::PipelineState
    @compute_pipelines = {} of Tuple(String, UInt64) => Tuple(RootLayout, DX::PipelineState)
    @texture_formats = Set(Graphics::TextureFormat).new
    # The active 2D pass: its output, format, timing and cached bindings.
    @active_output : Texture?
    @active_format = Graphics::ColorFormat::RGBA8
    @timed_2d : Tuple(String, Int32)?
    @bound_pipeline_2d : Tuple(Graphics::Draw2DStage, Graphics::DirectBlend)? = nil
    @bound_positions_2d : Buffer? = nil
    @bound_uvs_2d : Buffer? = nil
    @bound_indices_2d : Buffer? = nil
    @bound_tex_2d : Texture? = nil
    @bound_mask_2d : Texture? = nil
    @bound_tint_2d : Texture? = nil
    @bound_aux_2d : Texture? = nil
    @bound_sampler_2d : SamplerKey? = nil
    @bound_default_params_2d = false
    @default_paint_address_2d = 0_u64
    @textures_2d_scratch = Array(Texture?).new(6, nil)
    @samplers_2d_scratch = {0 => LINEAR, 1 => LINEAR, 3 => NEAREST, 5 => LINEAR}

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
      @slots = Array(FrameSlot).new(FRAMES_IN_FLIGHT) { FrameSlot.new(@native) }
      @list = @native.create_command_list(@slots[0].allocator)
      @list.close
      @fence = @native.create_fence
      @event = DX::Event.new
      @srv_heap = CPUDescriptors.new(@native, DX::DescriptorHeapType::CbvSrvUav)
      @rtv_heap = CPUDescriptors.new(@native, DX::DescriptorHeapType::Rtv)
      @dsv_heap = CPUDescriptors.new(@native, DX::DescriptorHeapType::Dsv)
      @null_srv = @srv_heap.allocate
      @native.create_shader_resource_view(nil, @srv_heap.handle(@null_srv), srv_desc(DX::Format::R8G8B8A8Unorm, 1))
      @samplers = SamplerHeap.new(self)
      @texture_formats = detect_texture_formats
      @timestamp_frequency = @queue.timestamp_frequency
    end

    private def current_slot : FrameSlot
      @slots[@slot_index]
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

    # Records commands in the block and submits them to the direct queue.
    # Waits for GPU completion only when *wait* is true or when reusing an
    # in-flight frame slot.
    def command(*, wait : Bool = false, & : DX::GraphicsCommandList ->)
      list = begin_list
      begin
        yield list
      rescue error
        abandon_list
        raise error
      end
      submit(wait: wait)
    end

    # Whether a command list is being recorded.
    def recording? : Bool
      @recording
    end

    private def begin_list : DX::GraphicsCommandList
      check
      raise Graphics::Error.new("Direct3D 12 command list already recording") if @recording
      slot = current_slot
      wait_for_fence(slot.fence_value) if slot.fence_value > 0
      slot.reclaim(@srv_heap, @rtv_heap, @dsv_heap)
      slot.fence_value = 0_u64
      slot.allocator.reset
      @list.reset(slot.allocator)
      @recording = true
      bind_heaps
      @list
    end

    private def bind_heaps : Nil
      @list.set_descriptor_heaps([current_slot.ring.heap, samplers.heap])
      @bound_tex_2d = nil
      @bound_mask_2d = nil
      @bound_tint_2d = nil
      @bound_aux_2d = nil
      @bound_sampler_2d = nil
    end

    private def submit(*, wait : Bool = false) : Nil
      slot = current_slot
      @list.close
      @queue.execute(@list)
      @fence_value += 1
      @queue.signal(@fence, @fence_value)
      slot.fence_value = @fence_value
      @recording = false
      @state_log.clear
      @storage_state_log.clear
      @slot_index = (@slot_index + 1) % FRAMES_IN_FLIGHT
      if wait
        wait_idle
      else
        reclaim_completed_slots
      end
    end

    private def abandon_list : Nil
      @list.close rescue nil
      @state_log.reverse_each { |texture, state| texture.state = state }
      @storage_state_log.reverse_each { |buffer, state| buffer.state = state }
      @recording = false
      @state_log.clear
      @storage_state_log.clear
      current_slot.reclaim(@srv_heap, @rtv_heap, @dsv_heap)
    end

    private def wait_for_fence(target : UInt64) : Nil
      return if target == 0 || @fence.completed_value >= target
      @fence.set_event_on_completion(target, @event)
      handle = @event.to_unsafe
      GCRuntime.blocking { LibD3D12Kernel.wait_for_single_object(handle, LibD3D12Kernel::INFINITE) }
      reason = @native.device_removed_reason
      @native.check(reason, "Direct3D 12 submission") if reason < 0
    end

    private def reclaim_completed_slots : Nil
      completed = @fence.completed_value
      @slots.each_with_index do |slot, index|
        next if @recording && index == @slot_index
        next if slot.fence_value == 0 || slot.fence_value > completed
        slot.reclaim(@srv_heap, @rtv_heap, @dsv_heap)
        slot.fence_value = 0_u64
      end
    end

    # Waits until the queue has finished every submission, outside the
    # garbage collector's view so a collection elsewhere need not wait for
    # this thread.
    def wait_idle : Nil
      @fence_value += 1
      @queue.signal(@fence, @fence_value)
      wait_for_fence(@fence_value)
      reclaim_completed_slots
    end

    # Returns the slot whose completion guarantees all prior GPU work is done,
    # or `nil` when the queue is already idle and not recording.
    private def retirement_slot : FrameSlot?
      return current_slot if @recording
      return if @fence.completed_value >= @fence_value
      @slots[(@slot_index - 1) % FRAMES_IN_FLIGHT]
    end

    # Releases *object* now if the GPU is idle, or after the newest in-flight
    # submission completes.
    def retire(object : DX::COMObject) : Nil
      if slot = retirement_slot
        slot.retired << object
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

    # Records a transition of *buffer* to *state* (no-op when it is there).
    def transition_storage(list : DX::GraphicsCommandList, buffer : StorageBuffer, state : DX::ResourceStates) : Nil
      return if buffer.state == state
      @storage_state_log << {buffer, buffer.state}
      list.transition(buffer.handle, buffer.state, state)
      buffer.state = state
    end

    # --- Buffers ----------------------------------------------------------

    def upload_buffer(bytes : Bytes) : Buffer
      check
      raise ArgumentError.new("Buffer extent must be positive") if bytes.empty?
      resource = @native.create_buffer(bytes.size, DX::HeapType::Default, DX::ResourceStates::CopyDest)
      begin
        command do |list|
          staging = current_slot.uploads.write(bytes, 16)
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

    # --- Compute & storage ------------------------------------------------

    def make_storage_buffer(byte_size : Int32, bytes : Bytes?) : StorageBuffer
      check
      size = {byte_size, 4}.max
      aligned = (size + 3) // 4 * 4
      initial_state = (bytes && !bytes.empty?) ? DX::ResourceStates::CopyDest : DX::ResourceStates::UnorderedAccess
      resource = @native.create_buffer(aligned, DX::HeapType::Default, initial_state, DX::ResourceFlags::AllowUnorderedAccess)
      buf = StorageBuffer.new(self, resource, aligned.to_u64, initial_state)
      if bytes && !bytes.empty?
        begin
          command do |list|
            staging = current_slot.uploads.write(bytes, 16)
            list.copy_buffer_region(resource, 0, staging.resource, staging.offset, bytes.size)
            transition_storage(list, buf, DX::ResourceStates::UnorderedAccess)
          end
        rescue error
          buf.close
          raise error
        end
      end
      buf
    end

    def read_storage_buffer(buffer : StorageBuffer, byte_size : Int32) : Bytes
      check_resource(buffer)
      raise Graphics::Error.new("Storage readback during a render pass") if @active_output
      size = {byte_size, buffer.size.to_i32}.min
      readback = @native.create_buffer(buffer.size, DX::HeapType::Readback)
      begin
        command(wait: true) do |list|
          previous = buffer.state
          transition_storage(list, buffer, DX::ResourceStates::CopySource)
          list.copy_buffer_region(readback, 0, buffer.handle, 0, size)
          transition_storage(list, buffer, previous)
        end
        readback.read(size)
      ensure
        readback.release
      end
    end

    def make_storage_image(width : Int32, height : Int32, format : Graphics::ColorFormat) : StorageTexture
      check
      native_format = color_format(format)
      resource = @native.create_texture_2d(width, height, native_format, flags: DX::ResourceFlags::AllowUnorderedAccess,
        initial_state: DX::ResourceStates::UnorderedAccess)
      srv = @srv_heap.allocate
      @native.create_shader_resource_view(resource, @srv_heap.handle(srv), srv_desc(native_format, 1))
      StorageTexture.new(Texture.new(self, resource, native_format, width, height, DX::ResourceStates::UnorderedAccess, srv))
    end

    def dispatch_compute(shader : Graphics::ComputeShader, bindings : Array(Tuple(Int32, ComputeResource)),
                         groups : Tuple(Int32, Int32, Int32)) : Nil
      check
      raise Graphics::Error.new("Compute dispatch during a render pass") if @active_output
      raise Graphics::BackendError.new("Compute shader #{shader.name} has no HLSL") if shader.hlsl.empty?
      layout, pipeline = compute_pipeline(shader)
      by_slot = {} of Int32 => ComputeResource
      bindings.each { |(slot, res)| by_slot[slot] = res }
      command do |list|
        list.set_compute_root_signature(layout.signature)
        list.set_pipeline_state(pipeline)
        layout.cbvs.each do |register, param|
          if raw = by_slot[register]?.as?(Bytes)
            address = current_slot.uploads.write(raw).address
            list.set_compute_root_constant_buffer_view(param, address)
          end
        end
        bind_compute_srvs(list, layout, by_slot) if layout.srv_count > 0
        bind_compute_uavs(list, layout, by_slot) if layout.uav_count > 0
        bind_compute_samplers(list, layout) unless layout.samplers.empty?
        list.dispatch(groups[0], groups[1], groups[2])
        list.resource_barrier(DX.uav_barrier)
      end
    end

    private def bind_compute_srvs(list : DX::GraphicsCommandList, layout : RootLayout,
                                  by_slot : Hash(Int32, ComputeResource)) : Nil
      first = current_slot.ring.allocate(layout.srv_count)
      bind_heaps if current_slot.ring.switched?
      layout.srv_count.times do |index|
        dest = current_slot.ring.heap.cpu_handle(first + index)
        case res = by_slot[index]?
        when StorageBuffer
          check_resource(res)
          transition_storage(list, res, DX::ResourceStates::NonPixelShaderResource)
          @native.create_shader_resource_view(res.handle, dest, raw_buffer_srv_desc(res.size))
        when Texture
          check_resource(res)
          transition(list, res, DX::ResourceStates::AllShaderResource)
          @native.copy_descriptors(1, dest, @srv_heap.handle(res.srv), DX::DescriptorHeapType::CbvSrvUav)
        when StorageTexture
          check_resource(res.texture)
          transition(list, res.texture, DX::ResourceStates::AllShaderResource)
          @native.copy_descriptors(1, dest, @srv_heap.handle(res.texture.srv), DX::DescriptorHeapType::CbvSrvUav)
        else
          @native.copy_descriptors(1, dest, @srv_heap.handle(@null_srv), DX::DescriptorHeapType::CbvSrvUav)
        end
      end
      list.set_compute_root_descriptor_table(layout.srv_parameter, current_slot.ring.heap.gpu_handle(first))
    end

    private def bind_compute_uavs(list : DX::GraphicsCommandList, layout : RootLayout,
                                  by_slot : Hash(Int32, ComputeResource)) : Nil
      first = current_slot.ring.allocate(layout.uav_count)
      bind_heaps if current_slot.ring.switched?
      layout.uav_count.times do |index|
        dest = current_slot.ring.heap.cpu_handle(first + index)
        case res = by_slot[index]?
        when StorageBuffer
          check_resource(res)
          transition_storage(list, res, DX::ResourceStates::UnorderedAccess)
          @native.create_unordered_access_view(res.handle, dest, raw_buffer_uav_desc(res.size))
        when StorageTexture
          check_resource(res.texture)
          transition(list, res.texture, DX::ResourceStates::UnorderedAccess)
          @native.create_unordered_access_view(res.texture.handle, dest, tex2d_uav_desc(res.texture.format))
        else
          @native.create_unordered_access_view(nil, dest, raw_buffer_uav_desc(4_u64))
        end
      end
      list.set_compute_root_descriptor_table(layout.uav_parameter, current_slot.ring.heap.gpu_handle(first))
    end

    private def bind_compute_samplers(list : DX::GraphicsCommandList, layout : RootLayout) : Nil
      registers = layout.samplers.keys
      indices = samplers.indices(registers.map { NEAREST })
      bind_heaps if samplers.switched?
      registers.each_with_index do |register, position|
        list.set_compute_root_descriptor_table(layout.samplers[register], samplers.heap.gpu_handle(indices[position]))
      end
    end

    private def compute_pipeline(shader : Graphics::ComputeShader) : Tuple(RootLayout, DX::PipelineState)
      key = {shader.name, shader.hlsl.hash}
      @compute_pipelines[key] ||= begin
        registers = parse_hlsl_registers(shader.hlsl)
        layout = RootLayout.new(@native, registers, flags: DX::RootSignatureFlags::None)
        bytecode = ShaderCache.compile(shader.hlsl, "cs_5_1", "main")
        pipeline = @native.create_compute_pipeline_state(layout.signature, bytecode)
        {layout, pipeline}
      end
    end

    private def parse_hlsl_registers(source : String) : Array(RootLayout::Register)
      registers = [] of RootLayout::Register
      source.scan(/register\(\s*([btus])(\d+)/) do |match|
        kind = case match[1]
               when "b" then :cbv
               when "t" then :srv
               when "u" then :uav
               else          :sampler
               end
        registers << {"reg_#{match[1]}#{match[2]}", kind, match[2].to_i, 0}
      end
      registers
    end

    private def raw_buffer_srv_desc(byte_size : UInt64) : LibDX::ShaderResourceViewDesc
      view = LibDX::ShaderResourceViewUnion.new
      view.buffer = LibDX::BufferSRV.new(first_element: 0_u64, num_elements: (byte_size // 4).to_u32,
        structure_byte_stride: 0_u32, flags: DX::BufferSRVFlags::Raw)
      LibDX::ShaderResourceViewDesc.new(format: DX::Format::R32Typeless, view_dimension: DX::SRVDimension::Buffer,
        shader_4_component_mapping: LibDX::D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING, view: view)
    end

    private def raw_buffer_uav_desc(byte_size : UInt64) : LibDX::UnorderedAccessViewDesc
      view = LibDX::UnorderedAccessViewUnion.new
      view.buffer = LibDX::BufferUAV.new(first_element: 0_u64, num_elements: (byte_size // 4).to_u32,
        structure_byte_stride: 0_u32, counter_offset_in_bytes: 0_u64, flags: DX::BufferUAVFlags::Raw)
      LibDX::UnorderedAccessViewDesc.new(format: DX::Format::R32Typeless, view_dimension: DX::UAVDimension::Buffer, view: view)
    end

    private def tex2d_uav_desc(format : DX::Format) : LibDX::UnorderedAccessViewDesc
      view = LibDX::UnorderedAccessViewUnion.new
      view.texture_2d = LibDX::Tex2DUAV.new(mip_slice: 0_u32, plane_slice: 0_u32)
      LibDX::UnorderedAccessViewDesc.new(format: format, view_dimension: DX::UAVDimension::Texture2D, view: view)
    end

    # --- Textures ---------------------------------------------------------

    MAX_EXTENT = 16384
    # The `b` register every 2D fragment stage's own parameter block shares.
    PARAMS_REGISTER_2D = Graphics::Draw2DUniforms::PARAMS_BINDING

    # Creates a texture in *format* (RGBA8 by default, sRGB per *srgb*;
    # RGBA16F with *hdr*), with a shader resource view and, for a *target* or
    # *allow_rt*, render target support. It starts in *state*.
    def allocate_texture(width : Int32, height : Int32, srgb : Bool, target : Bool, *, hdr = false, levels = 1,
                         format : DX::Format? = nil, state = DX::ResourceStates::AllShaderResource,
                         allow_rt : Bool = false) : Texture
      if width <= 0 || height <= 0 || width > MAX_EXTENT || height > MAX_EXTENT
        raise ArgumentError.new("Texture extent exceeds Direct3D 12 device/profile limit")
      end
      format ||= default_texture_format(srgb, target, hdr)
      flags = (target || allow_rt) ? DX::ResourceFlags::AllowRenderTarget : DX::ResourceFlags::None
      clear = target ? DX.clear_color(format, 0, 0, 0, 0) : nil
      resource = @native.create_texture_2d(width, height, format, mip_levels: levels, flags: flags, initial_state: state, clear_value: clear)
      srv = @srv_heap.allocate
      @native.create_shader_resource_view(resource, @srv_heap.handle(srv), srv_desc(format, levels))
      Texture.new(self, resource, format, width, height, state, srv, levels)
    end

    private def default_texture_format(srgb : Bool, target : Bool, hdr : Bool) : DX::Format
      return DX::Format::R16G16B16A16Float if hdr
      srgb && !target ? DX::Format::R8G8B8A8UnormSrgb : DX::Format::R8G8B8A8Unorm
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

    # Frees *texture*'s views and releases it once in-flight submissions finish.
    def release_texture(texture : Texture) : Nil
      return if @closed
      if slot = retirement_slot
        slot.freed_srvs << texture.srv if texture.srv >= 0
        slot.freed_rtvs << texture.rtv if texture.rtv >= 0
        slot.freed_dsvs << texture.dsv if texture.dsv >= 0
        slot.retired << texture.handle
      else
        @srv_heap.free(texture.srv)
        @rtv_heap.free(texture.rtv)
        @dsv_heap.free(texture.dsv)
        texture.handle.release
      end
    end

    private def srv_desc(format : DX::Format, levels : Int32, samples = 1, most_detailed : Int32 = 0) : LibDX::ShaderResourceViewDesc
      view = LibDX::ShaderResourceViewUnion.new
      dimension = samples > 1 ? DX::SRVDimension::Texture2DMS : DX::SRVDimension::Texture2D
      view.texture_2d = LibDX::Tex2DSRV.new(most_detailed_mip: most_detailed.to_u32, mip_levels: levels.to_u32,
        plane_slice: 0, resource_min_lod_clamp: 0) if samples == 1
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

    # Uploads level 0 and, with *levels* > 1, generates the mip chain on the
    # GPU (or on the CPU when `#cpu_mipmaps?` is true).
    def upload_texture(width : Int32, height : Int32, srgb : Bool, bytes : Bytes, levels = 1) : Texture
      check
      raise ArgumentError.new("Pixel extent mismatch") unless bytes.size.to_i64 == width.to_i64 * height * 4
      gpu_mips = levels > 1 && !@cpu_mipmaps
      output = allocate_texture(width, height, srgb, target: false, levels: levels, state: DX::ResourceStates::CopyDest,
        allow_rt: gpu_mips)
      begin
        if gpu_mips
          upload_and_generate_mipmaps(output, bytes)
        else
          write_levels(output, mip_chain(bytes, width, height, srgb, levels))
        end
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

    # Uploads level 0 into *texture* (currently in `CopyDest`) and generates
    # levels `1...texture.levels` on the GPU using linear-filtered fullscreen
    # passes, leaving all subresources in `AllShaderResource`.
    private def upload_and_generate_mipmaps(texture : Texture, level0 : Bytes) : Nil
      footprints = @native.copyable_footprints(texture.handle.desc, 0, 1)
      layout = layout_with_static_sampler(:downsample, InternalShaders::DOWNSAMPLE_REGISTERS, DX::Filter::MinMagMipLinear)
      pipeline = downsample_pipeline(texture.format, layout)
      command do |list|
        staging = current_slot.uploads.allocate(footprints.total_bytes, LibDX::D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT)
        fp = footprints.layouts[0]
        rows = footprints.row_counts[0].to_i32
        row_bytes = footprints.row_sizes[0].to_i32
        pitch = fp.footprint.row_pitch.to_i32
        rows.times do |row|
          (staging.pointer + fp.offset + row * pitch).copy_from(level0.to_unsafe + row * row_bytes, row_bytes)
        end
        fp.offset += staging.offset.to_u64
        list.copy_texture_region(DX.subresource_location(texture.handle, 0), DX.footprint_location(staging.resource, fp))
        @state_log << {texture, texture.state}
        (1...texture.levels).each do |level|
          prev_state = level == 1 ? DX::ResourceStates::CopyDest : DX::ResourceStates::RenderTarget
          list.transition(texture.handle, prev_state, DX::ResourceStates::AllShaderResource, (level - 1).to_u32)
          list.transition(texture.handle, DX::ResourceStates::CopyDest, DX::ResourceStates::RenderTarget, level.to_u32)
          mip_rtv = @rtv_heap.allocate
          current_slot.freed_rtvs << mip_rtv
          rtv_union = LibDX::RenderTargetViewUnion.new
          rtv_union.texture_2d = LibDX::Tex2DRTV.new(mip_slice: level.to_u32, plane_slice: 0_u32)
          rtv_desc = LibDX::RenderTargetViewDesc.new(format: texture.format, view_dimension: DX::RTVDimension::Texture2D, view: rtv_union)
          @native.create_render_target_view(texture.handle, @rtv_heap.handle(mip_rtv), rtv_desc)
          srv_index = current_slot.ring.allocate(1)
          bind_heaps if current_slot.ring.switched?
          @native.create_shader_resource_view(texture.handle, current_slot.ring.heap.cpu_handle(srv_index),
            srv_desc(texture.format, 1, 1, level - 1))
          dst_w = {texture.width >> level, 1}.max
          dst_h = {texture.height >> level, 1}.max
          list.set_render_targets([@rtv_heap.handle(mip_rtv)])
          list.set_viewport(0, 0, dst_w, dst_h)
          list.set_scissor_rect(0, 0, dst_w, dst_h)
          list.set_graphics_root_signature(layout.signature)
          list.set_pipeline_state(pipeline)
          list.set_primitive_topology(DX::PrimitiveTopology::Trianglelist)
          list.set_graphics_root_descriptor_table(layout.srv_parameter, current_slot.ring.heap.gpu_handle(srv_index))
          list.draw_instanced(3)
        end
        list.transition(texture.handle, DX::ResourceStates::RenderTarget, DX::ResourceStates::AllShaderResource, (texture.levels - 1).to_u32)
        texture.state = DX::ResourceStates::AllShaderResource
      end
    end

    private def downsample_pipeline(format : DX::Format, layout : RootLayout) : DX::PipelineState
      @downsample_pipelines[format] ||= begin
        vertex = ShaderCache.compile(InternalShaders::FULLSCREEN, "vs_5_1", "vs_main")
        fragment = ShaderCache.compile(InternalShaders::FULLSCREEN, "ps_5_1", "present_main")
        desc = DX::GraphicsPipelineDesc.new(layout.signature, vertex, fragment)
        desc.render_target_formats = [format]
        @native.create_graphics_pipeline_state(desc)
      end
    end

    # Copies tightly packed *levels* into every mip level of *texture*
    # (in `CopyDest`), leaving it shader-readable.
    private def write_levels(texture : Texture, levels : Array(Bytes)) : Nil
      footprints = @native.copyable_footprints(texture.handle.desc, 0, levels.size)
      command do |list|
        staging = current_slot.uploads.allocate(footprints.total_bytes, LibDX::D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT)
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
      allocate_texture(width, height, srgb, target: false, levels: levels, allow_rt: levels > 1)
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
        if @cpu_mipmaps
          write_levels(texture, mip_chain(bytes, width, height, srgb, texture.levels))
        else
          upload_and_generate_mipmaps(texture, bytes)
        end
        return
      end
      pitch = (width * 4 + 255) // 256 * 256
      command do |list|
        staging = current_slot.uploads.allocate(pitch * height, LibDX::D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT)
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
        command(wait: true) do |list|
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
      ring = current_slot.ring
      first = ring.allocate(layout.srv_count)
      bind_heaps if ring.switched?
      layout.srv_count.times do |index|
        texture = textures[index]?
        source = @srv_heap.handle(texture ? texture.srv : @null_srv)
        @native.copy_descriptors(1, ring.heap.cpu_handle(first + index), source, DX::DescriptorHeapType::CbvSrvUav)
      end
      list.set_graphics_root_descriptor_table(layout.srv_parameter, ring.heap.gpu_handle(first))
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
      address = current_slot.uploads.write(bytes).address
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

    def layout_with_static_sampler(name : Symbol, registers : Enumerable(RootLayout::Register),
                                   filter : DX::Filter = DX::Filter::MinMagMipPoint) : RootLayout
      @layouts[name] ||= RootLayout.new(@native, registers, [DX.static_sampler(0, filter)])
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
      case format
      in .rgba8?         then DX::Format::R8G8B8A8Unorm
      in .r8?            then DX::Format::R8Unorm
      in .rg8?           then DX::Format::R8G8Unorm
      in .rg16_f?        then DX::Format::R16G16Float
      in .r11_g11_b10_f? then DX::Format::R11G11B10Float
      in .rgba16_f?
        support = @native.format_support(DX::Format::R16G16B16A16Float)[0]
        required = DX::FormatSupport1::RenderTarget | DX::FormatSupport1::Blendable | DX::FormatSupport1::ShaderSample
        raise ArgumentError.new("Direct3D 12 device lacks blendable RGBA16F targets") unless support & required == required
        DX::Format::R16G16B16A16Float
      end
    end

    # The root signature of every 2D fragment stage: `Graphics::Shaders::Draw2D`
    # declares every register the stages use, with each stage's own
    # parameter block sharing one root constant buffer view
    # (`Graphics::Draw2DUniforms::PARAMS_BINDING`).
    private def layout_2d : RootLayout
      layout(:draw2d) { Graphics::Shaders::Draw2D::HLSL_REGISTERS }
    end

    private def pipeline_2d(format : Graphics::ColorFormat, stage : Graphics::Draw2DStage, mode : Graphics::DirectBlend) : DX::PipelineState
      @pipelines_2d[{format, stage, mode}] ||= begin
        vertex = ShaderCache.compile(Graphics::Shaders::Draw2D::DRAW2D_VERTEX.hlsl, "vs_5_1")
        hlsl = stage.is_a?(Graphics::Fragment2D) ? stage.hlsl : stage.shader.hlsl
        fragment = ShaderCache.compile(hlsl, "ps_5_1")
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
      output = destination || allocate_texture(width, height, false, target: true, format: color_format(format))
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
        reset_2d_bindings
      rescue error
        abort_render
        output.close unless destination
        raise error
      end
      output
    end

    def set_scissor(left : Int32, top : Int32, right : Int32, bottom : Int32) : Nil
      check
      output = @active_output || raise Graphics::Error.new("No active render pass")
      x0 = left.clamp(0, output.width)
      y0 = top.clamp(0, output.height)
      x1 = right.clamp(x0, output.width)
      y1 = bottom.clamp(y0, output.height)
      @list.set_scissor_rect(x0, y0, x1, y1)
    end

    # Encodes one 2D draw. *uniforms* is the packed
    # `Graphics::Shaders::Draw2D::Draw2D` block (`Graphics::Draw2DUniforms`),
    # *fragment* the stage that draws it (`Graphics::Draw2DFragment.for`) and
    # *params* that stage's parameter block (`Graphics::Draw2DUniforms#params`;
    # empty for a stage without one, which leaves its root view unset).
    def draw(positions : Buffer, uvs : Buffer, indices : Buffer, count : UInt32, texture : Texture, uniforms : Bytes,
             sampler : Graphics::Sampler, mask : Texture? = nil, *, vertex_tint : Texture, aux : Texture? = nil,
             blend = Graphics::DirectBlend::SourceOver, fragment : Graphics::Draw2DStage = Graphics::Draw2DFragment::Draw,
             params : Bytes = Bytes.empty, default_params : Bool = false)
      check
      output = @active_output || raise Graphics::Error.new("No active render pass")
      raise ArgumentError.new("Expected a #{Graphics::Shaders::Draw2D::Draw2D::SIZE}-byte Draw2D block") unless uniforms.size == Graphics::Shaders::Draw2D::Draw2D::SIZE
      check_resource(positions)
      check_resource(uvs)
      check_resource(indices)
      prepare_2d_textures(output, texture, mask, vertex_tint, aux)
      list = @list
      layout = layout_2d
      pipeline_key = {fragment, blend}
      unless pipeline_key == @bound_pipeline_2d
        list.set_pipeline_state(pipeline_2d(@active_format, fragment, blend))
        @bound_pipeline_2d = pipeline_key
      end
      bind_constants(list, layout, 2, uniforms)
      bind_2d_params(list, layout, params, default_params)
      bind_2d_descriptors(list, layout, sampler_2d(sampler), texture, mask || texture, vertex_tint, aux || texture)
      bind_2d_geometry(list, positions, uvs, indices)
      list.draw_indexed_instanced(count, 1, 0, 0, 0)
    end

    private def prepare_2d_textures(output : Texture, texture : Texture, mask : Texture?, vertex_tint : Texture, aux : Texture?) : Nil
      check_resource(texture)
      check_resource(vertex_tint)
      check_resource(mask) if mask
      check_resource(aux) if aux
      raise ArgumentError.new("Cannot sample the active render target") if output.same?(texture) || output.same?(mask) || output.same?(aux)
      transition(@list, texture, DX::ResourceStates::AllShaderResource)
      transition(@list, mask, DX::ResourceStates::AllShaderResource) if mask
      transition(@list, vertex_tint, DX::ResourceStates::AllShaderResource)
      transition(@list, aux, DX::ResourceStates::AllShaderResource) if aux
    end

    private def bind_2d_params(list : DX::GraphicsCommandList, layout : RootLayout, params : Bytes, default_params : Bool) : Nil
      return if params.empty?
      if default_params
        unless @bound_default_params_2d
          if @default_paint_address_2d == 0_u64
            @default_paint_address_2d = bind_constants(list, layout, PARAMS_REGISTER_2D, params)
          else
            bind_constants(list, layout, PARAMS_REGISTER_2D, @default_paint_address_2d)
          end
          @bound_default_params_2d = true
        end
      else
        bind_constants(list, layout, PARAMS_REGISTER_2D, params)
        @bound_default_params_2d = false
      end
    end

    private def bind_2d_descriptors(list : DX::GraphicsCommandList, layout : RootLayout, sampler_key : SamplerKey,
                                    texture : Texture, mask_tex : Texture, vertex_tint : Texture, aux_tex : Texture) : Nil
      unless sampler_key == @bound_sampler_2d
        @samplers_2d_scratch[0] = sampler_key
        bind_samplers(list, layout, @samplers_2d_scratch)
        @bound_sampler_2d = sampler_key
      end
      unless texture.same?(@bound_tex_2d) && mask_tex.same?(@bound_mask_2d) && vertex_tint.same?(@bound_tint_2d) && aux_tex.same?(@bound_aux_2d)
        @textures_2d_scratch[0] = texture
        @textures_2d_scratch[1] = mask_tex
        @textures_2d_scratch[2] = nil
        @textures_2d_scratch[3] = vertex_tint
        @textures_2d_scratch[4] = nil
        @textures_2d_scratch[5] = aux_tex
        bind_textures(list, layout, @textures_2d_scratch)
        @bound_tex_2d = texture
        @bound_mask_2d = mask_tex
        @bound_tint_2d = vertex_tint
        @bound_aux_2d = aux_tex
        if @bound_sampler_2d.nil?
          @samplers_2d_scratch[0] = sampler_key
          bind_samplers(list, layout, @samplers_2d_scratch)
          @bound_sampler_2d = sampler_key
        end
      end
    end

    private def bind_2d_geometry(list : DX::GraphicsCommandList, positions : Buffer, uvs : Buffer, indices : Buffer) : Nil
      unless positions.same?(@bound_positions_2d) && uvs.same?(@bound_uvs_2d)
        list.set_vertex_buffers(0, [vertex_view(positions, 8), vertex_view(uvs, 8)])
        @bound_positions_2d = positions
        @bound_uvs_2d = uvs
      end
      unless indices.same?(@bound_indices_2d)
        list.set_index_buffer(index_view(indices))
        @bound_indices_2d = indices
      end
    end

    private def reset_2d_bindings : Nil
      @bound_pipeline_2d = nil
      @bound_positions_2d = nil
      @bound_uvs_2d = nil
      @bound_indices_2d = nil
      @bound_tex_2d = nil
      @bound_mask_2d = nil
      @bound_tint_2d = nil
      @bound_aux_2d = nil
      @bound_sampler_2d = nil
      @bound_default_params_2d = false
      @default_paint_address_2d = 0_u64
      @textures_2d_scratch.fill(nil)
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
      reset_2d_bindings
      submit
    end

    # Drops a 2D pass that failed while recording.
    def abort_render
      return if @closed
      @active_output = nil
      @timed_2d = nil
      reset_2d_bindings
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
      reclaim_completed_slots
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
      @downsample_pipelines.each_value(&.release)
      @downsample_pipelines.clear
      @compute_pipelines.each_value do |(layout, pipeline)|
        pipeline.release
        layout.close
      end
      @compute_pipelines.clear
      @layouts.each_value(&.close)
      @layouts.clear
      @samplers.try &.close
      @samplers = nil
      @slots.each(&.close(@srv_heap, @rtv_heap, @dsv_heap))
      @slots.clear
      @srv_heap.close
      @rtv_heap.close
      @dsv_heap.close
      @closed = true
      @event.close
      @fence.release
      @list.release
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
