require "spec"
require "garnet-graphics-testing/vertex_shift"
require "../src/garnet-renderer-d3d12"
require "garnet-graphics-testing"

private alias DG = Garnet::Graphics
private alias DM = Garnet::Math::Mat4

private def rgba(image : DG::Image, x : Int32, y : Int32) : Array(Int32)
  offset = y * image.row_stride + x * 4
  Array(Int32).new(4) { |channel| image.pixels[offset + channel].to_i }
end

private def covered(image : DG::Image) : Int32
  (0...image.height).sum { |y| (0...image.width).count { |x| rgba(image, x, y)[3] > 0 } }
end

# A 4 × 4 floor at y = 0 with up-facing normals, seen from straight above.
private def floor_frame(view : DG::DebugView3D, size = 32) : DG::Frame3D
  stream = DG::Stream(Float32)
  mesh = DG::Mesh3D.new(stream.new([-2_f32, 0_f32, -2_f32, 2_f32, 0_f32, -2_f32, 2_f32, 0_f32, 2_f32, -2_f32, 0_f32, 2_f32]),
    DG::Stream(UInt32).new([0_u32, 2_u32, 1_u32, 0_u32, 3_u32, 2_u32]),
    normals: stream.new([0_f32, 1_f32, 0_f32, 0_f32, 1_f32, 0_f32, 0_f32, 1_f32, 0_f32, 0_f32, 1_f32, 0_f32]))
  eye = Garnet::Math::Vec3.new(0_f32, 5_f32, 0_f32)
  camera = DM.orthographic(3_f32, 3_f32, 0.1_f32, 20_f32) *
           DM.look_at(eye, Garnet::Math::Vec3.new(0_f32, 0_f32, 0_f32), Garnet::Math::Vec3.new(0_f32, 0_f32, -1_f32))
  material = DG::Material3D.new(tint: Garnet::Color.new(0.8_f32, 0.3_f32, 0.2_f32, 1_f32))
  DG::Frame3D.new([DG::Draw3D.new(mesh, material: material)], camera, DG::RenderTarget.new(size, size),
    Garnet::Color::TRANSPARENT, eye: eye, debug_view: view)
end

# Two overlapping unit quads, one behind the other, under an orthographic camera.
private def overlap_frame(view : DG::DebugView3D) : DG::Frame3D
  material = DG::Material3D.new(unlit: true)
  near = DG::Draw3D.new(DG::Mesh3D::PLANE, DM.identity.translate(-0.75_f32, 0.5_f32, -2_f32), material: material)
  far = DG::Draw3D.new(DG::Mesh3D::PLANE, DM.identity.translate(-0.25_f32, 0.5_f32, -3_f32), material: material)
  DG::Frame3D.new([near, far], DM.orthographic(2_f32, 2_f32, 0.1_f32, 20_f32), DG::RenderTarget.new(32, 32),
    Garnet::Color::TRANSPARENT, debug_view: view)
end

describe "Direct3D 12 debug views" do
  it "keeps per-draw vertex offsets in debug and auxiliary passes" do
    renderer = Garnet::D3D12::Renderer.new
    begin
      Garnet::Graphics::Testing.vertex_shift_frames.each do |pass, frame|
        image = renderer.readback(renderer.render(frame))
        pixels = image.pixels.to_a
        clear = pixels[0, 4]
        covered = [4, 16, 28].map { |x| pixels[16 * image.row_stride + x * 4, 4] != clear }
        covered.should eq([true, false, true]), "#{pass} coverage was #{covered}"
      end
    ensure
      renderer.close
    end
  end

  it "renders every view of a lit scene" do
    renderer = Garnet::D3D12::Renderer.new
    begin
      DG::DebugView3D.values.each do |view|
        image = renderer.readback(renderer.render(floor_frame(view)))
        covered(image).should be > 0
      end
    ensure
      renderer.close
    end
  end

  it "shows an up-facing plane's normal as green" do
    renderer = Garnet::D3D12::Renderer.new
    begin
      image = renderer.readback(renderer.render(floor_frame(DG::DebugView3D::Normals)))
      red, green, blue, alpha = rgba(image, 16, 16)
      red.should be_close(128, 3)
      green.should eq(255)
      blue.should be_close(128, 3)
      alpha.should eq(255)
    ensure
      renderer.close
    end
  end

  it "adds overlapping layers in the overdraw view, ignoring depth" do
    renderer = Garnet::D3D12::Renderer.new
    begin
      image = renderer.readback(renderer.render(overlap_frame(DG::DebugView3D::Overdraw)))
      single = rgba(image, 6, 16)  # the near quad alone
      double = rgba(image, 14, 16) # both quads
      empty = rgba(image, 28, 4)   # neither
      single[0].should be > 0
      double[0].should be > single[0] + single[0] // 2
      empty.should eq([0, 0, 0, 0])
    ensure
      renderer.close
    end
  end

  it "rasterizes edges only in the wireframe view where the device has line fill" do
    renderer = Garnet::D3D12::Renderer.new
    begin
      wireframe = covered(renderer.readback(renderer.render(floor_frame(DG::DebugView3D::Wireframe, 48))))
      solid = covered(renderer.readback(renderer.render(floor_frame(DG::DebugView3D::Albedo, 48))))
      solid.should eq(48 * 48)
      if renderer.wireframe_lines?
        wireframe.should be > 0
        wireframe.should be < solid // 2
      else
        wireframe.should eq(solid)
      end
    ensure
      renderer.close
    end
  end

  it "draws custom-program materials with the built-in program in debug views" do
    renderer = Garnet::D3D12::Renderer.new
    begin
      plain = renderer.readback(renderer.render(floor_frame(DG::DebugView3D::Normals)))
      frame = floor_frame(DG::DebugView3D::Normals)
      draws = frame.map do |draw|
        DG::Draw3D.new(draw.mesh, draw.transform, material: DG::Materials3D.stylized_lit)
      end
      custom = DG::Frame3D.new(draws, frame.view_projection, frame.target, Garnet::Color::TRANSPARENT, eye: frame.eye,
        debug_view: DG::DebugView3D::Normals)
      rgba(renderer.readback(renderer.render(custom)), 16, 16).should eq(rgba(plain, 16, 16))
    ensure
      renderer.close
    end
  end
end

describe "Direct3D 12 GPU timings" do
  it "times the scene, SSAO, edge and 2D passes while enabled and nothing while disabled" do
    renderer = Garnet::D3D12::Renderer.new
    begin
      timings = renderer.gpu_timings
      unless timings
        # Devices without timestamp queries report timings as unavailable.
        renderer.gpu_timings.should be_nil
        next
      end
      renderer.gpu_timings.should be(timings)
      frame = floor_frame(DG::DebugView3D::Lit)
      lit = DG::Frame3D.new(frame.to_a, frame.view_projection, frame.target, Garnet::Color::BLACK, eye: frame.eye,
        ssao: DG::SSAO3D.new, edges: DG::Edges3D.new)
      quad = [DG::Draw.new(Garnet::Graphics::Testing.quad, DG::Material.new(DG::TextureRegion.new(DG::Drawing.white)))]
      3.times { renderer.render(lit) }
      timings.latest.should be_empty
      timings.frames.should eq(0)

      timings.enabled = true
      4.times { renderer.render(lit) }
      timings.frames.should be > 0
      names = timings.latest.map(&.name)
      names.should eq(["scene", "ssao", "edges"])
      timings.latest.each(&.milliseconds.should(be >= 0.0))
      timings.total_milliseconds.should be > 0.0

      lit.profile_label = "material.preview.17"
      4.times { renderer.render(lit) }
      _, passes = timings.snapshot
      passes.map(&.name).should eq(["material.preview.17", "ssao", "edges"])

      lit.profile_label = nil
      4.times { renderer.render(lit) }
      timings.latest.map(&.name).should eq(["scene", "ssao", "edges"])

      4.times { renderer.render(quad, DG::RenderTarget.new(8, 8)) }
      timings.latest.map(&.name).should eq(["2d"])

      timings.enabled = false
      frames = timings.frames
      renderer.render(lit)
      timings.latest.should be_empty
      timings.frames.should eq(frames)
    ensure
      renderer.close
    end
  end
end
