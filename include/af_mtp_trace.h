#pragma once
// Writer for the training records of the MTP adapter (AF_MTP_TRACE_OUT). Used by the scheduler thread of rank 0 only.

#include "af_mtp_adapter.h"

#include <cstdint>
#include <string>

namespace nc {

class AfMtpTraceWriter {
public:
    ~AfMtpTraceWriter();
    // Continues a file that holds whole records and refuses any other. "" or why it cannot be used. `cap` counts the records already there.
    std::string open(const std::string& path, int64_t cap);
    bool active() const { return fd_ >= 0; }         // false before open(), when the file is full and after a write error
    int64_t records() const { return records_; }
    // Appends n records with one write and no buffer of its own, so an engine that is killed loses at most the current step.
    // Takes fewer at the limit. After a failed write the file is cut back to whole records and nothing more is written.
    void add(const AfMtpTraceRec* recs, int n);

private:
    void close_file();
    std::string path_;
    int     fd_ = -1;
    int64_t records_ = 0, cap_ = 0;
};

} // namespace nc
