/**
 * A floating point color target that a layer's objects add into before a
 * resolve pass normalizes the sums.
 */
export class WebGLAccumulationTarget {
  public readonly textureUnits: readonly [number, number];

  private readonly gl_: WebGL2RenderingContext;
  private readonly format_: number;
  private framebuffer_: WebGLFramebuffer | null = null;
  private textures_: WebGLTexture[] = [];
  private width_ = 0;
  private height_ = 0;

  constructor(
    gl: WebGL2RenderingContext,
    textureUnits: readonly [number, number]
  ) {
    this.gl_ = gl;
    this.textureUnits = textureUnits;
    // Blending into 32-bit float needs its own extension; half float does not.
    this.format_ =
      gl.getExtension("EXT_color_buffer_float") &&
      gl.getExtension("EXT_float_blend")
        ? gl.RGBA32F
        : gl.RGBA16F;
  }

  public get textures(): readonly WebGLTexture[] {
    if (!this.textures_.length) {
      throw new Error("Accumulation textures have not been allocated");
    }
    return this.textures_;
  }

  /** Reads the sums under one pixel, or `null` before the first draw. */
  public read(x: number, y: number, attachment: 0 | 1): Float32Array | null {
    const gl = this.gl_;
    if (!this.framebuffer_ || this.format_ !== gl.RGBA32F) return null;
    const out = new Float32Array(4);
    const previous = gl.getParameter(gl.FRAMEBUFFER_BINDING);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.framebuffer_);
    gl.readBuffer(gl.COLOR_ATTACHMENT0 + attachment);
    gl.readPixels(x, y, 1, 1, gl.RGBA, gl.FLOAT, out);
    gl.readBuffer(gl.COLOR_ATTACHMENT0);
    gl.bindFramebuffer(gl.FRAMEBUFFER, previous);
    return out;
  }

  public get width() {
    return this.width_;
  }

  public get height() {
    return this.height_;
  }

  public bind(width: number, height: number) {
    const gl = this.gl_;
    if (
      !this.textures_.length ||
      this.width_ !== width ||
      this.height_ !== height
    ) {
      this.dispose();
      this.framebuffer_ = gl.createFramebuffer();
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.framebuffer_);
      this.textureUnits.forEach((unit, i) => {
        const texture = gl.createTexture();
        gl.activeTexture(gl.TEXTURE0 + unit);
        gl.bindTexture(gl.TEXTURE_2D, texture);
        gl.texStorage2D(gl.TEXTURE_2D, 1, this.format_, width, height);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
        gl.framebufferTexture2D(
          gl.FRAMEBUFFER,
          gl.COLOR_ATTACHMENT0 + i,
          gl.TEXTURE_2D,
          texture,
          0
        );
        this.textures_.push(texture);
      });
      gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1]);
      const status = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
      if (status !== gl.FRAMEBUFFER_COMPLETE) {
        this.dispose();
        throw new Error(`Accumulation framebuffer is incomplete (${status})`);
      }
      this.width_ = width;
      this.height_ = height;
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.framebuffer_);
  }

  public dispose() {
    if (this.framebuffer_) this.gl_.deleteFramebuffer(this.framebuffer_);
    for (const texture of this.textures_) this.gl_.deleteTexture(texture);
    this.framebuffer_ = null;
    this.textures_ = [];
    this.width_ = 0;
    this.height_ = 0;
  }
}
