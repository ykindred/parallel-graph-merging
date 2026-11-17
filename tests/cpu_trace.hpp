// Included only by the validation target, inside the CPU implementation namespace.
// The production target has no environment lookup or trace instrumentation.
void check_round(Pool& hist,Pool& active,const Buffer<U>& flags,U n,int rounds,int round) {
    const char* path=std::getenv("GGM_TRACE_REFERENCE");
    const char* output=std::getenv("GGM_TRACE_OUTPUT");
    if ((!path || !*path) && (!output || !*output)) return;
    parlay::parallel_for(0,n,[&](size_t q) {
        for (U j=hist.w[q];j<40;j++) hist.e[size_t(q)*40+j]={std::numeric_limits<float>::infinity(),nil};
        for (U j=active.w[q];j<8;j++) active.e[size_t(q)*8+j]={std::numeric_limits<float>::infinity(),nil};
    },1024);
    U header[5]={0x47545231,n,U(rounds),40,8};
    struct Segment { const void* data; size_t bytes; };
    Segment segments[]={{hist.w.p,size_t(n)*4},{hist.e.p,size_t(n)*40*sizeof(Entry)},
        {active.w.p,size_t(n)*4},{active.e.p,size_t(n)*8*sizeof(Entry)},{flags.p,size_t(n)*4}};
    size_t stride=0; for (auto s:segments) stride+=s.bytes;
    if (output && *output) {
        int out=open(output,O_WRONLY|O_CLOEXEC|(round?O_APPEND:O_TRUNC));
        if (out<0) throw std::runtime_error("cannot open RAM output trace");
        struct statfs fs{};
        if (fstatfs(out,&fs)||fs.f_type!=0x01021994) { close(out); throw std::runtime_error("trace must be RAM-backed"); }
        auto append=[&](const void* data,size_t bytes) {
            const char* p=static_cast<const char*>(data);
            while (bytes) {
                ssize_t done=write(out,p,bytes);
                if (done<0 && errno==EINTR) continue;
                if (done<=0) { close(out); throw std::runtime_error("RAM trace write failed"); }
                p+=done; bytes-=done;
            }
        };
        if (!round) append(header,sizeof header);
        for (auto s:segments) append(s.data,s.bytes);
        close(out);
    }
    if (!path || !*path) return;
    int fd=open(path,O_RDONLY|O_CLOEXEC);
    if (fd<0) throw std::runtime_error("cannot open RAM reference trace");
    struct statfs fs{}; struct stat sb{};
    bool valid=fstatfs(fd,&fs)==0&&fs.f_type==0x01021994&&fstat(fd,&sb)==0&&
        size_t(sb.st_size)==sizeof header+size_t(rounds)*stride;
    if (!valid) { close(fd); throw std::runtime_error("invalid RAM reference trace"); }
    size_t length=sb.st_size;
    auto map=static_cast<const char*>(mmap(nullptr,length,PROT_READ,MAP_PRIVATE,fd,0));
    close(fd);
    if (map==MAP_FAILED) throw std::runtime_error("cannot map RAM reference trace");
    bool equal=std::memcmp(map,header,sizeof header)==0;
    const char* p=map+sizeof header+size_t(round)*stride;
    for (auto s:segments) { equal=equal&&std::memcmp(p,s.data,s.bytes)==0; p+=s.bytes; }
    munmap(const_cast<char*>(map),length);
    if (!equal) throw std::runtime_error("Top40/Top8/expanded mismatch in round "+std::to_string(round));
}
