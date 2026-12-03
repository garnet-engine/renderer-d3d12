require "spec"
require "../src/garnet-renderer-d3d12"

private alias FG = Garnet::Graphics

private def with_d3d12(&)
  renderer = Garnet::D3D12::Renderer.new
  begin
    yield renderer
  ensure
    renderer.close
  end
end

private def fpixel(image, x, y)
  Array(UInt8).new(4) { |channel| image.pixels[y * image.row_stride + x * 4 + channel] }
end

private def alphas(image : FG::Image) : Array(UInt8)
  Array(UInt8).new(image.width * image.height) { |index| image.pixels[(index // image.width) * image.row_stride + (index % image.width) * 4 + 3] }
end

# Planar reflections, HDR targets and outlines, as graphics-testing's
# composition spec checks every backend.
describe "Direct3D 12 3D composition" do
  it "clips 3D geometry against ClipPlane3D and renders mirrored planar reflections" do
    m = Garnet::Math::Mat4
    v = Garnet::Math::Vec3
    target = FG::RenderTarget.new(64, 64)
    camera = m.orthographic(4_f32, 4_f32, 0.1_f32, 20_f32)
    # Single-sided (CCW) red quad above y=0 (y in [0, 2]) and blue quad below y=0 (y in [-2, 0])
    stream = FG::Stream(Float32)
    ccw_quad = ->(y0 : Float32, y1 : Float32) do
      FG::Mesh3D.new(
        stream.new([-1_f32, y0, -4_f32, 1_f32, y0, -4_f32, 1_f32, y1, -4_f32, -1_f32, y1, -4_f32]),
        FG::Stream(UInt32).new([0_u32, 1_u32, 2_u32, 0_u32, 2_u32, 3_u32]),
        uvs: stream.new([0_f32, 1_f32, 1_f32, 1_f32, 1_f32, 0_f32, 0_f32, 0_f32]))
    end
    red_mat = FG::Material3D.new(tint: Garnet::Color.new(1_f32, 0_f32, 0_f32, 1_f32), unlit: true, double_sided: false)
    blue_mat = FG::Material3D.new(tint: Garnet::Color.new(0_f32, 0_f32, 1_f32, 1_f32), unlit: true, double_sided: false)
    pillar = FG::Draw3D.new(ccw_quad.call(-2_f32, 2_f32), material: red_mat)
    above_draw = FG::Draw3D.new(ccw_quad.call(0.1_f32, 1.8_f32), material: red_mat)
    below_draw = FG::Draw3D.new(ccw_quad.call(-1.8_f32, -0.1_f32), material: blue_mat)
    plane = FG::ClipPlane3D.above_y(0_f32)

    with_d3d12 do |renderer|
      # 1) Clip plane discards fragments with y < 0
      clipped_frame = FG::Frame3D.new([pillar], camera, target, Garnet::Color::BLACK, clip_plane: plane)
      clipped = renderer.readback(renderer.render(clipped_frame))
      fpixel(clipped, 32, 16)[0].should eq(255_u8) # top half (y > 0) kept
      fpixel(clipped, 32, 48)[0].should eq(0_u8)   # bottom half (y < 0) clipped

      # 2) Frame3D#reflection mirrors y >= 0, clips y < 0, and preserves single-sided front faces
      scene_frame = FG::Frame3D.new([above_draw, below_draw], camera, target, Garnet::Color::BLACK, eye: v.new(0_f32, 1_f32, 0_f32))
      refl_tex = renderer.render(scene_frame.reflection(plane))
      refl = renderer.readback(refl_tex)
      # Red quad (originally y > 0) appears mirrored into the bottom half (y = 48)
      fpixel(refl, 32, 48)[0].should eq(255_u8)
      fpixel(refl, 32, 48)[2].should eq(0_u8)
      # Underwater blue quad (y < 0) is clipped and does not appear in the top half (y = 16)
      fpixel(refl, 32, 16)[0].should eq(0_u8)
      fpixel(refl, 32, 16)[2].should eq(0_u8)

      # 3) Reflection texture can be sampled on a 3D water quad
      water = FG::Draw3D.new(ccw_quad.call(-2_f32, 2_f32),
        material: FG::Material3D.new(texture: refl_tex, unlit: true))
      water_img = renderer.readback(renderer.render(FG::Frame3D.new([water], camera, target, Garnet::Color::BLACK)))
      fpixel(water_img, 32, 48)[0].should eq(255_u8)
      fpixel(water_img, 32, 16)[2].should eq(0_u8)
    end
  end

  it "multisamples HDR targets and outlined frames and lowers unsupported counts" do
    m = Garnet::Math::Mat4
    camera = m.orthographic(2_f32, 2_f32, 0.1_f32, 20_f32)
    model = m.identity.translate(0_f32, 0_f32, -2_f32).rotate_z(0.37_f32).translate(-0.5_f32, 0.5_f32, 0_f32)
    quad = FG::Draw3D.new(FG::Mesh3D::PLANE, model, material: FG::Material3D.new(unlit: true), highlighted: true)
    with_d3d12 do |renderer|
      hdr = renderer.render(FG::Frame3D.new([quad], camera, FG::RenderTarget.new(48, 48, format: FG::ColorFormat::RGBA16F, msaa: 4)))
      hdr.resource.info.format.hdr?.should be_true
      expect_raises(ArgumentError, /Tone map/) { renderer.readback(hdr) }
      mapped = renderer.readback(renderer.render(FG::ToneMap.new(exposure: 1_f32).drawing(hdr), FG::RenderTarget.new(48, 48), samples: 1))
      alphas(mapped).count { |alpha| 0 < alpha < 255 }.should be > 40
      outline = FG::Outline3D.new(Garnet::Color.new(1_f32, 0_f32, 0_f32, 1_f32), 2_f32)
      outlined = renderer.readback(renderer.render(FG::Frame3D.new([quad], camera, FG::RenderTarget.new(48, 48, msaa: 4), outline: outline)))
      fpixel(outlined, 24, 24).should eq([255_u8, 255_u8, 255_u8, 255_u8])
      (0...48).any? { |x| (p = fpixel(outlined, x, 24))[0] > 25 && p[1] == 0 }.should be_true
      renderer.readback(renderer.render(FG::Frame3D.new([quad], camera, FG::RenderTarget.new(48, 48, msaa: 8)))).width.should eq(48)
    end
  end
end
