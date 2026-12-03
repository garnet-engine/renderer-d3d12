module Garnet::D3D12::Execution
  # Non-shader-visible descriptor slots (one per texture view), in pages
  # that grow on demand, with freed slots reused.
  class CPUDescriptors
    PAGE = 1024

    @heaps = [] of DX::DescriptorHeap
    @free = [] of Int32
    @next = 0

    def initialize(@device : DX::Device, @type : DX::DescriptorHeapType)
    end

    def allocate : Int32
      if slot = @free.pop?
        return slot
      end
      slot = @next
      @heaps << @device.create_descriptor_heap(@type, PAGE) if slot // PAGE >= @heaps.size
      @next += 1
      slot
    end

    def handle(slot : Int32) : DX::CPUDescriptorHandle
      @heaps[slot // PAGE].cpu_handle(slot % PAGE)
    end

    def free(slot : Int32) : Nil
      @free << slot if slot >= 0
    end

    def close : Nil
      @heaps.each(&.release)
      @heaps.clear
      @free.clear
      @next = 0
    end
  end

  # Shader-visible CBV/SRV/UAV descriptors for the command list being
  # recorded. Each draw takes a contiguous block and copies its views in;
  # a full heap is set aside and recording continues in another (the
  # device rebinds the heaps). Everything is reclaimed once the GPU has
  # finished the submission.
  class DescriptorRing
    SIZE = 16384

    getter heap : DX::DescriptorHeap
    @used = 0
    @spare = [] of DX::DescriptorHeap
    @retired = [] of DX::DescriptorHeap
    @switched = false

    def initialize(@device : DX::Device)
      @heap = create
    end

    # Reserves *count* consecutive descriptors and returns the first index.
    def allocate(count : Int32) : Int32
      raise ArgumentError.new("Descriptor block exceeds a heap") if count > SIZE
      if @used + count > SIZE
        @retired << @heap
        @heap = @spare.pop? || create
        @used = 0
        @switched = true
      end
      first = @used
      @used += count
      first
    end

    # Whether the heap changed since the last call.
    def switched? : Bool
      switched = @switched
      @switched = false
      switched
    end

    # Starts over once the GPU has finished every recorded block.
    def reset : Nil
      @spare.concat(@retired)
      @retired.clear
      @used = 0
      @switched = false
    end

    def close : Nil
      reset
      @spare.each(&.release)
      @spare.clear
      @heap.release
    end

    private def create : DX::DescriptorHeap
      @device.create_descriptor_heap(DX::DescriptorHeapType::CbvSrvUav, SIZE, shader_visible: true)
    end
  end

  # A sampler state, as cached in the shader-visible sampler heap.
  record SamplerKey, filter : Int32, address_u : Int32, address_v : Int32, address_w : Int32,
    lod_bias : Float32, anisotropy : UInt32, min_lod : Float32, max_lod : Float32 do
    def native : LibDX::SamplerDesc
      LibDX::SamplerDesc.new(filter: DX::Filter.new(filter), address_u: DX::TextureAddressMode.new(address_u),
        address_v: DX::TextureAddressMode.new(address_v), address_w: DX::TextureAddressMode.new(address_w),
        mip_lod_bias: lod_bias, max_anisotropy: anisotropy, comparison_func: DX::ComparisonFunc::Never,
        border_color: StaticArray[0_f32, 0_f32, 0_f32, 0_f32], min_lod: min_lod, max_lod: max_lod)
    end
  end

  # The shader-visible sampler heap: every distinct sampler gets one
  # descriptor, kept across submissions. When the heap fills, the device
  # retires it and starts a new one.
  class SamplerHeap
    SIZE = 2048

    getter heap : DX::DescriptorHeap
    @cache = {} of SamplerKey => Int32
    @switched = false

    def initialize(@device : Device)
      @heap = create
    end

    # The descriptor index of each of *keys*, creating the missing ones.
    def indices(keys : Array(SamplerKey)) : Array(Int32)
      missing = keys.uniq.count { |key| !@cache.has_key?(key) }
      if @cache.size + missing > SIZE
        @device.retire(@heap)
        @heap = create
        @cache.clear
        @switched = true
      end
      keys.map do |key|
        @cache[key] ||= begin
          index = @cache.size
          @device.native.create_sampler(key.native, @heap.cpu_handle(index))
          index
        end
      end
    end

    # Whether the heap changed since the last call.
    def switched? : Bool
      switched = @switched
      @switched = false
      switched
    end

    def close : Nil
      @cache.clear
      @heap.release
    end

    private def create : DX::DescriptorHeap
      @device.native.create_descriptor_heap(DX::DescriptorHeapType::Sampler, SIZE, shader_visible: true)
    end
  end

  # Upload-heap memory for constants and staging, handed out in aligned
  # slices of persistently mapped pages and reclaimed after each
  # submission. Larger requests get a buffer of their own.
  class UploadArena
    PAGE = 4 << 20

    record Slice, resource : DX::Resource, offset : Int32, pointer : UInt8*, address : UInt64

    private record Page, resource : DX::Resource, base : UInt8*, address : UInt64

    @pages = [] of Page
    @current = 0
    @offset = 0
    @large = [] of DX::Resource

    def initialize(@device : DX::Device)
    end

    def allocate(size : Int, align : Int = 256) : Slice
      if size > PAGE
        resource = @device.create_buffer(size, DX::HeapType::Upload)
        @large << resource
        return Slice.new(resource, 0, resource.map(0, 0...0).as(UInt8*), resource.gpu_virtual_address)
      end
      offset = (@offset + align - 1) // align * align
      if @pages.empty? || offset + size > PAGE
        @current += 1 unless @pages.empty?
        offset = 0
      end
      while @pages.size <= @current
        resource = @device.create_buffer(PAGE, DX::HeapType::Upload)
        @pages << Page.new(resource, resource.map(0, 0...0).as(UInt8*), resource.gpu_virtual_address)
      end
      page = @pages[@current]
      @offset = offset + size.to_i32
      Slice.new(page.resource, offset, page.base + offset, page.address + offset)
    end

    # Copies *bytes* into a new slice.
    def write(bytes : Bytes, align : Int = 256) : Slice
      slice = allocate({bytes.size, 1}.max, align)
      slice.pointer.copy_from(bytes.to_unsafe, bytes.size)
      slice
    end

    # Reclaims every slice once the GPU has finished with them.
    def reset : Nil
      @current = 0
      @offset = 0
      @large.each(&.release)
      @large.clear
    end

    def close : Nil
      reset
      @pages.each(&.resource.release)
      @pages.clear
    end
  end
end
