module Garnet::D3D12::Execution
  # Per-pass GPU timestamps in one timestamp query heap, ring-buffered
  # over `FRAMES` frames of `QUERIES` queries each.
  #
  # A pass reserves its queries in the current frame (`#reserve`), writes
  # timestamps into them (`#stamp`), names its intervals with `#add` and
  # resolves them into a readback buffer at the end of its command list
  # (`#resolve`). The renderer waits for every submission, so a closed
  # frame's results are always available: `#end_frame` reads them and
  # moves on to the next slot.
  class GpuTimer
    FRAMES  =   5
    QUERIES = 256

    # :nodoc:
    # One frame's slot: its named intervals (pairs of query indices), how
    # many queries it has handed out, how many are resolved, and the fence
    # value that guarantees its timestamps have landed in the readback buffer.
    class Slot
      getter passes = [] of Tuple(String, Array(Tuple(Int32, Int32)))
      property used = 0
      property resolved = 0
      property fence_value = 0_u64
      property? pending = false
      property anchor_cpu_ns : Int64 = 0_i64

      def clear : Nil
        @passes.clear
        @used = 0
        @resolved = 0
        @fence_value = 0_u64
        @pending = false
        @anchor_cpu_ns = 0_i64
      end
    end

    @heap : DX::QueryHeap
    @readback : DX::Resource
    @slots : Array(Slot)
    @current = 0
    @pending = Deque(Int32).new

    # *frequency* is the queue's timestamp ticks per second.
    def initialize(device : DX::Device, @frequency : UInt64)
      @slots = Array(Slot).new(FRAMES) { Slot.new }
      @heap = device.create_query_heap(DX::QueryHeapType::Timestamp, FRAMES * QUERIES)
      @readback = device.create_buffer(FRAMES * QUERIES * 8, DX::HeapType::Readback)
    end

    # Reserves *count* consecutive queries of the current frame. Returns the
    # first query, or `nil` when the frame has no room left (that pass goes
    # unmeasured).
    def reserve(count : Int32) : Int32?
      slot = @slots[@current]
      return if slot.used + count > QUERIES
      slot.anchor_cpu_ns = Crystal::System::Time.ticks.to_i64! if slot.used == 0
      first = @current * QUERIES + slot.used
      slot.used += count
      first
    end

    # Writes a timestamp into *query* once every earlier command in *list*
    # has finished.
    def stamp(list : DX::GraphicsCommandList, query : Int32) : Nil
      list.end_query(@heap, DX::QueryType::Timestamp, query)
    end

    # Names a pass of the current frame, measured over the summed
    # *intervals* (start and end queries).
    def add(name : String, intervals : Array(Tuple(Int32, Int32))) : Nil
      @slots[@current].passes << {name, intervals} unless intervals.empty?
    end

    # Records the copy of the queries written since the last resolve into
    # the readback buffer, at the end of *list*.
    def resolve(list : DX::GraphicsCommandList) : Nil
      slot = @slots[@current]
      count = slot.used - slot.resolved
      return if count <= 0
      first = @current * QUERIES + slot.resolved
      list.resolve_query_data(@heap, DX::QueryType::Timestamp, first, count, @readback, first * 8)
      slot.resolved = slot.used
    end

    # Closes the current frame (when it measured anything) and yields every
    # closed frame whose fence has completed, oldest first.
    def end_frame(completed_fence : UInt64, latest_fence : UInt64, & : Array(Graphics::GPUPassTiming) ->) : Nil
      slot = @slots[@current]
      if slot.passes.empty?
        slot.clear
      else
        slot.fence_value = latest_fence
        slot.pending = true
        @pending << @current
        @current = (@current + 1) % FRAMES
        if @slots[@current].pending?
          @pending.delete(@current)
        end
        @slots[@current].clear
      end
      while index = @pending.first?
        ready = @slots[index]
        break if ready.fence_value > completed_fence
        @pending.shift
        passes = read_slot(index, ready)
        ready.clear
        yield passes
      end
    end

    private def read_slot(index : Int32, slot : Slot) : Array(Graphics::GPUPassTiming)
      base = index * QUERIES
      ticks = @readback.read(slot.resolved * 8, base * 8)
      values = Slice(UInt64).new(slot.resolved) { |offset| IO::ByteFormat::LittleEndian.decode(UInt64, ticks[offset * 8, 8]) }
      first_tick = values.empty? ? 0_u64 : values[0]
      slot.passes.map do |name, intervals|
        elapsed = intervals.sum(0_u64) do |start, finish|
          start - base < values.size && finish - base < values.size ? values[finish - base] &- values[start - base] : 0_u64
        end
        start_ns = if slot.anchor_cpu_ns > 0 && (first_pair = intervals.first?) && first_pair[0] - base < values.size
                     offset_ticks = values[first_pair[0] - base] &- first_tick
                     slot.anchor_cpu_ns + (offset_ticks.to_f64 * 1_000_000_000.0 / @frequency).to_i64
                   end
        Graphics::GPUPassTiming.new(name, elapsed.to_f64 * 1000.0 / @frequency, start_ns: start_ns)
      end
    end

    def close : Nil
      @heap.release
      @readback.release
    end
  end

  class Device
    @timestamp_frequency = 0_u64
    @timer : GpuTimer?

    # Whether the direct queue writes timestamps.
    def timestamps? : Bool
      @timestamp_frequency > 0
    end

    # Whether passes are being timed (see `#timer`).
    def timing? : Bool
      !@timer.nil?
    end

    # The pass timer, created on first use. Only called while timings are on.
    def timer : GpuTimer
      check
      raise Graphics::Error.new("Direct3D 12 queue lacks timestamp queries") unless timestamps?
      @timer ||= GpuTimer.new(@native, @timestamp_frequency)
    end

    # Ends the timed frame, yielding each completed frame's passes.
    def end_timing_frame(& : Array(Graphics::GPUPassTiming) ->) : Nil
      @timer.try &.end_frame(@fence.completed_value, @fence_value) { |passes| yield passes }
    end

    # Stops timing and frees the query heap after draining in-flight work.
    def stop_timing : Nil
      wait_idle if @timer
      @timer.try &.close
      @timer = nil
    end
  end

  # Records the named intervals of one command list's passes into queries
  # reserved up front.
  # :nodoc:
  class PassClock
    @intervals = {} of String => Array(Tuple(Int32, Int32))

    def initialize(@timer : GpuTimer, @list : DX::GraphicsCommandList, @next : Int32)
    end

    # Brackets the commands the block records with a pair of timestamps
    # counted towards *name*.
    def time(name : String, &) : Nil
      start = @next
      @next += 2
      @timer.stamp(@list, start)
      yield
      @timer.stamp(@list, start + 1)
      (@intervals[name] ||= [] of Tuple(Int32, Int32)) << {start, start + 1}
    end

    # Hands the passes to the timer, in the order they first ran, and
    # resolves their queries.
    def finish : Nil
      @intervals.each { |name, intervals| @timer.add(name, intervals) }
      @timer.resolve(@list)
    end
  end
end
