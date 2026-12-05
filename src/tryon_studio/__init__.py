"""tryon-studio: virtual try-on with open-weight models only.

The package has one contract: a person image and a garment image go in, an
image of that person wearing that garment comes out. Two engines implement it:

* ``composite`` - CPU only, no model weights, fast, visibly a composite.
* ``fashn``    - FASHN VTON v1.5 (Apache-2.0 weights), photoreal, needs ~8 GB VRAM.

Nothing here calls a hosted AI API. Every pixel is produced by code in this
repository or by open-weight checkpoints the user downloads.
"""

__version__ = "0.1.0"
