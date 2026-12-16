#pragma once

#include <httplib.h>

namespace ninfer::serve {

// Returns false for an identity body, which the ordinary request reader handles.
bool read_coded_systemone_request(const httplib::Request& request, httplib::Response& response,
                                  const httplib::ContentReader& reader, std::size_t limit,
                                  const httplib::Server::Handler& handler);

} // namespace ninfer::serve
