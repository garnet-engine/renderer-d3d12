require "spec"
require "../src/garnet-renderer-d3d12"

private def with_texture_renderer(&)
  renderer = Garnet::D3D12::Renderer.new
  begin
    yield renderer
  ensure
    renderer.close
  end
end

private alias Gfx = Garnet::Graphics

# The garnet-graphics codec fixtures: the sibling checkout in a workspace,
# else the installed shard.
private TEXTURE_FIXTURES = begin
  sibling = File.expand_path("../../graphics/spec/fixtures/textures", __DIR__)
  Dir.exists?(sibling) ? sibling : File.expand_path("../lib/garnet-graphics/spec/fixtures/textures", __DIR__)
end

private def fixture_texture(name : String) : Gfx::Texture
  path = File.join(TEXTURE_FIXTURES, name)
  case File.extname(name)
  when ".dds"
    io = IO::Memory.new
    Gfx::KTX2.write(io, File.open(path) { |file| Gfx::DDS.read(file) })
    Gfx::Texture.load(Garnet::Content::MemorySource.new(io.to_slice), Gfx::KTX2Decoder.new)
  when ".exr" then Gfx::Texture.load(Garnet::Content::FileSource.new(path), Gfx::OpenEXRDecoder.new, mipmaps: true)
  else             Gfx::Texture.load(Garnet::Content::FileSource.new(path), Gfx::KTX2Decoder.new)
  end
end

# Level *level* of a precomputed *texture*, decoded on the CPU into a plain
# RGBA8 texture.
private def decoded_level(texture : Gfx::Texture, level : Int32) : Gfx::Texture
  source = texture.resource.source.as(Garnet::Content::Source)
  decoder = texture.resource.decoder || raise "no decoder"
  data = (source.open { |io| decoder.texture_data(io) } || raise "no data").with_mip_chain(texture.resource.mip_levels).decoded
  Gfx::Texture.new(Gfx::Image.new(data.level_width(level), data.level_height(level), data.levels[level], nil, data.color_space, data.alpha_mode))
end

private def nearest_draw(texture : Gfx::Texture) : Gfx::Draw
  mesh = Gfx::Mesh.new(
    Gfx::Stream(Float32).new([-1_f32, 1_f32, -1_f32, -1_f32, 1_f32, 1_f32, 1_f32, -1_f32]),
    Gfx::Stream(Float32).new([0_f32, 0_f32, 0_f32, 1_f32, 1_f32, 0_f32, 1_f32, 1_f32]),
    Gfx::Stream(UInt32).new([0_u32, 1_u32, 2_u32, 2_u32, 1_u32, 3_u32]))
  Gfx::Draw.new(mesh, Gfx::Material.new(Gfx::TextureRegion.new(texture), Gfx::Sampler.new(Gfx::Filter::Nearest, mip: Gfx::MipFilter::Nearest)))
end

private def difference(a : Gfx::Image, b : Gfx::Image) : Tuple(Int32, Float64)
  x, y = a.bytes, b.bytes
  largest = 0
  total = 0_i64
  a.height.times do |row|
    (a.width * 4).times do |column|
      delta = (x[row * a.row_stride + column].to_i32 - y[row * b.row_stride + column]).abs
      largest = {largest, delta}.max
      total += delta
    end
  end
  {largest, total / (a.width * a.height * 4)}
end

describe "precomputed textures" do
  it "draws BCn, ASTC and half-float levels like their CPU decoding, natively or decoded" do
    with_texture_renderer do |renderer|
      {"BC1.dds", "BC3.dds", "BC4.dds", "BC5.dds", "BC7_mips.dds", "astc_4x4.ktx2", "astc_6x6.ktx2",
       "astc_12x10.ktx2", "astc_8x8_linear.ktx2", "env_float_piz.exr"}.each do |name|
        texture = fixture_texture(name)
        renderer.prepare(texture).levels.should eq(texture.resource.mip_levels)
        (0...{texture.resource.mip_levels, 2}.min).each do |level|
          target = Gfx::RenderTarget.new(texture.width >> level, texture.height >> level)
          drawn = renderer.readback(renderer.render([nearest_draw(texture)], target))
          expected = renderer.readback(renderer.render([nearest_draw(decoded_level(texture, level))], target))
          largest, mean = difference(drawn, expected)
          # GPUs decode sRGB blocks straight to linear light and the
          # reference first to 8-bit sRGB, so a few levels may differ.
          unless largest <= 4 && mean <= 0.5
            path = renderer.supports?(texture.format) ? "native" : "decoded"
            fail "#{name} level #{level} (#{texture.format}, #{path}): largest difference #{largest}, mean #{mean}"
          end
        end
      end
      renderer.supports?(Gfx::TextureFormat::RGBA16F).should be_true
    end
  end
end
