#include "serve/systemone_transport.h"

#include <zlib.h>
#include <zstd.h>

#include <algorithm>
#include <array>
#include <limits>
#include <string_view>

namespace ninfer::serve {
namespace {

constexpr std::size_t kDecodeBufferSize = 16 * 1024;

class InflateDecoder {
public:
    explicit InflateDecoder(bool gzip)
        : gzip_(gzip), valid_(inflateInit2(&stream_, MAX_WBITS + (gzip ? 16 : 0)) == Z_OK) {}
    ~InflateDecoder() { if (valid_) { inflateEnd(&stream_); } }
    InflateDecoder(const InflateDecoder&) = delete;
    InflateDecoder& operator=(const InflateDecoder&) = delete;

    [[nodiscard]] bool valid() const { return valid_; }
    [[nodiscard]] bool finished() const { return finished_; }

    bool push(std::string_view input, const httplib::ContentReceiver& output) {
        std::array<char, kDecodeBufferSize> buffer;
        const auto max_input = (std::numeric_limits<uInt>::max)();
        while (!input.empty()) {
            if (finished_) {
                if (!gzip_ || inflateReset(&stream_) != Z_OK) { return false; }
                finished_ = false;
            }
            const auto count = static_cast<uInt>((std::min)(input.size(), std::size_t(max_input)));
            stream_.next_in  = const_cast<Bytef*>(reinterpret_cast<const Bytef*>(input.data()));
            stream_.avail_in = count;
            do {
                stream_.next_out  = reinterpret_cast<Bytef*>(buffer.data());
                stream_.avail_out = static_cast<uInt>(buffer.size());
                const int code    = inflate(&stream_, Z_NO_FLUSH);
                if (code == Z_BUF_ERROR && stream_.avail_in == 0) { break; }
                if (code != Z_OK && code != Z_STREAM_END) { return false; }
                if (!output(buffer.data(), buffer.size() - stream_.avail_out)) { return false; }
                finished_ = code == Z_STREAM_END;
            } while (!finished_ && (stream_.avail_in != 0 || stream_.avail_out == 0));
            const auto consumed = count - stream_.avail_in;
            if (consumed == 0) { return false; }
            input.remove_prefix(consumed);
        }
        return true;
    }

private:
    z_stream stream_{};
    bool gzip_;
    bool valid_;
    bool finished_ = false;
};

class ZstdDecoder {
public:
    ZstdDecoder() = default;
    ~ZstdDecoder() { ZSTD_freeDCtx(context_); }
    ZstdDecoder(const ZstdDecoder&) = delete;
    ZstdDecoder& operator=(const ZstdDecoder&) = delete;

    [[nodiscard]] bool valid() const { return context_ != nullptr; }
    [[nodiscard]] bool finished() const { return finished_; }

    bool push(std::string_view input, const httplib::ContentReceiver& output) {
        std::array<char, kDecodeBufferSize> buffer;
        ZSTD_inBuffer source{input.data(), input.size(), 0};
        ZSTD_outBuffer destination{buffer.data(), buffer.size(), 0};
        while (source.pos < source.size || (!finished_ && destination.pos == destination.size)) {
            destination.pos = 0;
            const auto remaining = ZSTD_decompressStream(context_, &destination, &source);
            if (ZSTD_isError(remaining) || !output(buffer.data(), destination.pos)) { return false; }
            finished_ = remaining == 0;
        }
        return true;
    }

private:
    ZSTD_DCtx* context_ = ZSTD_createDCtx();
    bool finished_ = false;
};

template <typename Decoder>
void read_body(Decoder& decoder, const httplib::Request& request, httplib::Response& response,
               const httplib::ContentReader& reader, std::size_t limit,
               const httplib::Server::Handler& handler) {
    if (!decoder.valid()) {
        response.status = httplib::StatusCode::InternalServerError_500;
        return;
    }
    httplib::Request decoded = request;
    decoded.body.clear();
    bool limit_exceeded = false;
    const httplib::ContentReceiver output = [&](const char* data, std::size_t size) {
        if (size > limit - decoded.body.size()) {
            limit_exceeded = true;
            return false;
        }
        decoded.body.append(data, size);
        return true;
    };
    const bool complete = reader.read_raw([&](const char* data, std::size_t size) {
        return decoder.push({data, size}, output);
    });
    if (limit_exceeded) {
        response.status = httplib::StatusCode::PayloadTooLarge_413;
    } else if (complete) {
        if (!decoder.finished()) {
            response.status = httplib::StatusCode::BadRequest_400;
            return;
        }
        decoded.headers.erase("Content-Encoding");
        handler(decoded, response);
    }
}

} // namespace

bool read_coded_systemone_request(const httplib::Request& request, httplib::Response& response,
                                  const httplib::ContentReader& reader, std::size_t limit,
                                  const httplib::Server::Handler& handler) {
    const auto count = request.get_header_value_count("Content-Encoding");
    const auto coding = request.get_header_value("Content-Encoding");
    const auto is_coding = [&](const char* expected) {
        return httplib::detail::case_ignore::equal(coding, expected);
    };
    if (count == 0 || (count == 1 && is_coding("identity"))) { return false; }

    const bool gzip = is_coding("gzip") || is_coding("x-gzip");
    if (count == 1 && (gzip || is_coding("deflate"))) {
        InflateDecoder decoder(gzip);
        read_body(decoder, request, response, reader, limit, handler);
    } else if (count == 1 && is_coding("zstd")) {
        ZstdDecoder decoder;
        read_body(decoder, request, response, reader, limit, handler);
    } else {
        response.status = httplib::StatusCode::UnsupportedMediaType_415;
    }
    return true;
}

} // namespace ninfer::serve
