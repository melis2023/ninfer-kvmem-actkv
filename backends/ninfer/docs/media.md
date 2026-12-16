# Images and video

Submit media, allow remote URLs and control image reuse.

[Return to HTTP serving](https://iamwavecut.github.io/ninfer-all/docs/serving.html)

## Multimodal request

Start the server with `--vision` before sending media:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen3.8-27b",
    "messages": [{
      "role": "user",
      "content": [
        {"type": "image_url", "image_url": {"url": "https://example.com/image.png"}},
        {"type": "text", "text": "Describe this image."}
      ]
    }],
    "max_tokens": 128
  }'
```

OpenAI image and video sources may be base64 data URLs, or HTTP(S) URLs on a server started with
[`--media-urls`](#media-urls), as this example needs.

## Media URLs

The server fetches the HTTP(S) image and video URLs of a request (Chat Completions, Responses,
Messages, `/v1/systemone` and `/v1/decisions`) only when it is started with `--media-urls SIZE`,
for example `--media-urls 20M`, or `media-urls = 20M` in a
[launch configuration file](https://iamwavecut.github.io/ninfer-all/docs/configuration.html#launch-configuration-files). SIZE is the largest file that one
URL may return: a number with the unit `K`, `M` or `G`, each a power of 1024 (`KB`, `KiB` and the
like are the same), at most `256M`. The default `0` refuses every media URL with 400
`media_urls_disabled`; data URLs need no option. A request's media together stay within 256 MiB
and `--max-request-mib`.

A fetch:

- uses HTTP or HTTPS only, verifies the server's TLS certificate and host name, and sends no
  credentials, goes through no proxy and decodes no `Content-Encoding`;
- connects only to the address that the host name resolved to, and only when that address is
  outside loopback, private, shared, link-local, documentation, benchmarking, reserved and multicast
  networks, including the IPv6 forms that carry such an IPv4 address;
- follows at most 3 redirects, checks each new address the same way, and refuses a redirect from
  HTTPS to HTTP;
- stops at SIZE bytes, 5 s without a connection, 60 s in all, or the request's deadline or
  cancellation.

A refused URL or address returns 400 `invalid_media`, a file over SIZE 400
`media_budget_exceeded`, a failed fetch 502 `media_fetch_failed` (an untrusted certificate among
them) and a timeout 504 `media_fetch_timeout`.

### Trusted certificates

HTTPS (media URLs and the [MCP relay](https://iamwavecut.github.io/ninfer-all/docs/server-endpoints.html#webui)) uses Mbed TLS 4.3.0, which every build compiles in
from its pinned release (TLS 1.2 and 1.3), so no build needs a system TLS or HTTP library. It
trusts the PEM bundle that the `SSL_CERT_FILE` environment variable names, else the certificate
directory that `SSL_CERT_DIR` names, else the system's certificates: on Windows the certificate
store, on Linux the first of `/etc/ssl/certs/ca-certificates.crt`, `/etc/pki/tls/certs/ca-bundle.crt`,
`/etc/ssl/ca-bundle.pem`, `/etc/pki/tls/cacert.pem` and `/etc/ssl/cert.pem` that exists (else the
first of the directories `/etc/ssl/certs`, `/etc/pki/tls/certs` and `/usr/share/ca-certificates`).
The container images install Ubuntu's or Debian's `ca-certificates`. A host without any of these
needs `SSL_CERT_FILE`.

## Media formats

Linux builds, the Linux archives and the container images contain FFmpeg 9.0.2, built with only
these formats ([`cmake/NinferFFmpeg.cmake`](../cmake/NinferFFmpeg.cmake)):

| Media | Formats |
|---|---|
| Images | JPEG, PNG, WebP, BMP, GIF, PPM, PGM, PBM |
| Video containers | MP4, MOV, WebM, Matroska, animated GIF |
| Video codecs | H.264, HEVC, AV1, VP8, VP9, MPEG-4 Part 2 |

Decoding ignores audio tracks. A file in another format returns HTTP 400 `invalid_media`.
`tests/test_media_decode.cpp` decodes a sample of each listed format and refuses AVI, FFV1 video
in Matroska and TIFF. The Windows archives decode through the FFmpeg DLLs they ship, which come from
vcpkg and have a different set of formats; PNG images decode without FFmpeg there.

A JPEG, PNG or WebP image with an Exif orientation reaches the model upright, as a viewer shows it.

Text and media requests use one complete-prompt context contract. After chat-template rendering and
media-token expansion, the result must fit Engine `--max-context`. The Vision tower encodes a
prompt's items one at a time, so their merged tokens together are bounded only by the context;
`--vision-max-merged` bounds one item. A prompt's prepared patches all stay referenced until its
tower has run, so together they take at most `--media-live-mib` (2 GiB holds about 170,000 merged
Qwen tokens). There is no fixed image/video item-count limit: item count is admitted through
aggregate source-byte, decoded-pixel, context and live-memory budgets.

### Adaptive video geometry

`--vision-adaptive-video` (off by default) enables resource-bounded native video geometry on
Qwen4 and Qwen3.8-Flash-Next. It keeps the checkpoint's sampling and timestamps, scales the
spatial area on the 32-pixel grid, and caps each two-frame group at half of
`--vision-max-merged`. The clip's merged-token budget is also bounded by 75% of the configured
context and the live-media capacity; aggregate request admission still applies. Selected frames
are resized before retaining them, and immutable patch-buffer views split the clip into native
execution items that fit the existing Vision workspace. The sampled source-work limit for this
mode is 8 Gi-pixels; encoded-media and HTTP limits stay unchanged. Images and other model
families retain their existing preprocessing. This option changes spatial detail and token
counts; it does not promise identical model output to checkpoint geometry.

### Vision embedding cache

With `--vision --vision-embedding-cache`, Qwen4 and Flash-Next can reuse projected BF16 image
and video embeddings in RAM. The prompt prefix and the placement of the media can change.
The encoder instance, prepared patches, geometry and encoder position controls must match.
This option works with resident and overlay Vision. It is off by default.

A miss runs the usual encoder. The server copies the output into the [prepared media cache](#prepared-media-cache)
only if it fits both byte limits. The copy counts against the live limit until the last reference
is released. Setting `--media-cache-mib 0` disables reuse. Entries expire when evicted or when
the engine exits.

### Prepared media cache

Media cache misses run as independent decode → resize → BF16-pack tasks on a bounded host worker
pool. Prepared payloads are keyed by SHA-256 of the acquired bytes plus modality and applicable
preprocessing settings (including the adaptive video geometry policy), so repeated media
in later requests reuses the exact immutable BF16 patch input; concurrent identical misses use one
single-flight build. `--media-cache-mib` bounds LRU-retained payloads, while
`--media-live-mib` bounds every cache-, request-, or runtime-referenced payload. Cache eviction does
not invalidate a request reference, and live bytes are returned only when the final reference is
released. Requests preparing media hold, in arrival order, the most patch bytes their parts may take
(each image at its resize bound, each video at its clip budget in adaptive mode or one item's
budget otherwise), together at most `--media-live-mib`, so
concurrent partial builds cannot deadlock the memory account. A prompt without media does not wait
for them.

An expanded prompt beyond `--max-context` returns HTTP 400 `context_length_exceeded`, including
the prepared token count and configured context ceiling. A media preprocessing resource rejection,
such as prepared patches beyond `--media-live-mib`, returns HTTP 400 `media_budget_exceeded`.
HTTP 413 `request_too_large` means the body exceeded `--max-request-mib` before JSON parsing.
For a compressed System One request, the limit applies to both the encoded and decoded body.
