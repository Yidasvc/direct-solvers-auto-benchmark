/*
PETSc binary AIJ and Vec reader (C++17, single header)
=====================================================

Read a binary AIJ matrix into zero-based CSC storage, with row indices sorted
within each column. The reader also loads PETSc Vec right-hand sides. Supported
scalar types are double and std::complex<double>.

Requirements: 64-bit Linux or macOS with POSIX pread.
Example build: g++ -O3 -std=c++17 -fopenmp app.cpp -o app
OpenMP builds request eight threads by default without changing the caller's
global OpenMP settings. Builds without OpenMP read serially.

Examples:
    #include "petsc8_io.hpp"
    auto a = petsc8::read_csc<double>("matrix.r64.petsc");
    auto b = petsc8::read_rhs<double>("rhs.r64.petsc");
    // Column c uses indices k in [a.colptr[c], a.colptr[c+1]).
    // a.rowidx[k] is the row of a.values[k].
    // b.values[c*b.rows + r] is row r of RHS column c.

    using Z = std::complex<double>;
    auto info = petsc8::inspect_matrix("matrix.c128.petsc");
    auto z = petsc8::read_csc<Z>("matrix.c128.petsc");
    auto bz = petsc8::read_rhs<Z>("rhs.c128.petsc");
    // MatrixInfo provides rows, cols, nnz, is_complex, and index_bytes.
    // An empty matrix has no scalar payload from which to infer its type.
    // inspect_matrix reports it as real; the complex reader can also load it.

An optional Options argument controls the reader. Defaults are eight threads,
8 MiB I/O blocks, and a 256 MiB histogram budget.

On-disk layout (standard big-endian PETSc binary):
  Mat: PetscInt {1211216, rows, cols, nnz}, followed by PetscInt row counts,
       zero-based PetscInt column indices, and PetscScalar values in CSR order.
  Vec: PetscInt {1211214, length}, followed by PetscScalar values.
  Each successive Vec represents an RHS column. Native PETSc reads it with
  successive VecLoad calls. Complex values store interleaved real and
  imaginary binary64 components.

The matrix file must contain one Mat object. The reader supports 32- and
64-bit disk indices, with dimensions up to UINT32_MAX and 64-bit CSC offsets.
It validates file lengths, row counts, indices, and finite values. Supported
scalar payloads are FP64 and complex128. Compressed files, dense Mat objects,
and special or negative index encodings are outside this reader's format.
Symmetric, Hermitian, and skew-symmetric inputs should be expanded to full
AIJ storage before writing the PETSc binary file.

The reader uses block pread, byte-order conversion, and a stable CSR-to-CSC
conversion. Large private histograms fall back to atomic scatter and
in-place sorting. Output arrays own their storage. Peak host memory includes
both matrix representations, offsets, and temporary workspace. This is a
single-host loader.

Format references:
    https://petsc.org/release/manualpages/Mat/MatLoad/
    https://petsc.org/release/manualpages/Vec/VecLoad/
*/
#ifndef MATRIX_COLLECTION_PETSC8_IO_HPP
#define MATRIX_COLLECTION_PETSC8_IO_HPP
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>
#include <sys/stat.h>
#include <unistd.h>

namespace petsc8 {
using offset_type = std::uint64_t;
using index_type = std::uint32_t;
struct Options {
    int threads = 8;
    std::size_t block_bytes = 8u << 20;
    std::size_t histogram_bytes = 256u << 20;
};
struct MatrixInfo {
    offset_type rows=0, cols=0, nnz=0;
    bool is_complex=false;
    unsigned index_bytes=4;
};
template<class Scalar> struct CSC {
    offset_type rows=0, cols=0;
    std::vector<offset_type> colptr;
    std::vector<index_type> rowidx;
    std::vector<Scalar> values;
    offset_type nnz() const noexcept { return values.size(); }
};
template<class Scalar> struct RHS {
    offset_type rows=0, cols=0;
    std::vector<Scalar> values; // column major; all original RHS columns
};
namespace detail {
inline void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(std::string("petsc8: ")+message);
}
struct File {
    int fd=-1;
    offset_type size=0;
    explicit File(const std::string& path) {
        fd=::open(path.c_str(), O_RDONLY);
        if(fd<0) throw std::runtime_error("petsc8: cannot open "+path+": "+std::strerror(errno));
        struct stat st{};
        if(::fstat(fd,&st)!=0 || st.st_size<0) { ::close(fd); fd=-1; check(false,"cannot stat file"); }
        size=static_cast<offset_type>(st.st_size);
    }
    ~File() { if(fd>=0) ::close(fd); }
    File(const File&)=delete;
    File& operator=(const File&)=delete;
};
inline offset_type add(offset_type a,offset_type b) {
    check(b<=std::numeric_limits<offset_type>::max()-a,"size overflow"); return a+b;
}
inline offset_type mul(offset_type a,offset_type b) {
    check(!b || a<=std::numeric_limits<offset_type>::max()/b,"size overflow"); return a*b;
}
inline void pread_exact(int fd,void* p,std::size_t n,offset_type off) {
    auto b=static_cast<unsigned char*>(p);
    while(n) {
        const auto got=::pread(fd,b,std::min(n,std::size_t(8u<<20)),static_cast<off_t>(off));
        if(got<0 && errno==EINTR) continue;
        check(got>0,"truncated file or pread failure");
        b+=got; n-=static_cast<std::size_t>(got); off+=static_cast<offset_type>(got);
    }
}
inline bool little() { const std::uint16_t v=1; return *reinterpret_cast<const unsigned char*>(&v)==1; }
inline offset_type be_int(const unsigned char* p,unsigned w) {
    if(w==4) { std::uint32_t v; std::memcpy(&v,p,4); return little()?__builtin_bswap32(v):v; }
    offset_type v; std::memcpy(&v,p,8); return little()?__builtin_bswap64(v):v;
}
inline offset_type positive_int(const unsigned char* p,unsigned w) {
    const auto v=be_int(p,w);
    check(v <= (w==4?offset_type(INT32_MAX):offset_type(INT64_MAX)),"negative/unsupported PETSc integer");
    return v;
}
inline unsigned int_width(int fd,offset_type off,offset_type size,offset_type classid) {
    unsigned char h[8]{}; check(off<=size && size-off>=8,"missing PETSc object header");
    pread_exact(fd,h,8,off);
    if(be_int(h,4)==classid) return 4;
    check(be_int(h,8)==classid,"wrong PETSc object class id"); return 8;
}
inline MatrixInfo inspect(File& f) {
    MatrixInfo z; z.index_bytes=int_width(f.fd,0,f.size,1211216);
    unsigned char h[32]{}; pread_exact(f.fd,h,4*z.index_bytes,0);
    z.rows=positive_int(h+z.index_bytes,z.index_bytes);
    z.cols=positive_int(h+2*z.index_bytes,z.index_bytes);
    z.nnz=positive_int(h+3*z.index_bytes,z.index_bytes);
    check(z.rows<=UINT32_MAX && z.cols<=UINT32_MAX,"dimensions exceed CSC index range");
    check(!(z.index_bytes==4 && z.nnz==INT32_MAX),"PETSc nnz sentinel is unsupported");
    const auto base=mul(add(add(4,z.rows),z.nnz),z.index_bytes);
    const auto real_size=add(base,mul(z.nnz,8));
    const auto complex_size=add(base,mul(z.nnz,16));
    check(f.size==real_size || f.size==complex_size,"matrix file length/scalar precision mismatch");
    z.is_complex=z.nnz!=0 && f.size==complex_size;
    return z;
}
inline void validate(const Options& o) {
    check(o.threads>=1 && o.threads<=1024 && o.block_bytes>0,"invalid reader options");
}
inline void parallel_read(File& f,void* dst,offset_type off,offset_type bytes,const Options& o) {
    check(off<=f.size && bytes<=f.size-off,"file range overflow");
    const auto blocks=bytes/o.block_bytes+(bytes%o.block_bytes!=0);
    std::atomic<bool> bad{false};
    #pragma omp parallel for num_threads(o.threads) schedule(static)
    for(offset_type k=0;k<blocks;++k) {
        const auto begin=k*o.block_bytes;
        try { pread_exact(f.fd,static_cast<unsigned char*>(dst)+begin,
                         static_cast<std::size_t>(std::min<offset_type>(o.block_bytes,bytes-begin)),off+begin); }
        catch(...) { bad.store(true,std::memory_order_relaxed); }
    }
    check(!bad,"parallel pread failed");
}
template<class T> constexpr unsigned components() {
    static_assert(std::is_same<T,double>::value || std::is_same<T,std::complex<double>>::value,
                  "Scalar must be double or std::complex<double>");
    return std::is_same<T,double>::value?1:2;
}
inline double native_double(const unsigned char* p) { double v; std::memcpy(&v,p,8); return v; }
template<class T> inline T scalar(const unsigned char* p) {
    if constexpr(std::is_same<T,double>::value) return native_double(p);
    else return T(native_double(p),native_double(p+8));
}
inline void decode_values(unsigned char* p,offset_type count,int threads) {
    if(!little()) return;
    #pragma omp parallel for num_threads(threads) schedule(static)
    for(offset_type k=0;k<count;++k) {
        offset_type v; std::memcpy(&v,p+k*8,8); v=__builtin_bswap64(v); std::memcpy(p+k*8,&v,8);
    }
}
template<class T> inline void heap_sort(index_type* row,T* val,offset_type n) {
    const auto down=[&](offset_type root,offset_type end) {
        while(root<end/2) {
            auto child=root*2+1;
            if(child+1<end && row[child]<row[child+1]) ++child;
            if(row[root]>=row[child]) break;
            std::swap(row[root],row[child]); std::swap(val[root],val[child]); root=child;
        }
    };
    for(auto start=n/2;start>0;) down(--start,n);
    for(auto end=n;end>1;) { --end; std::swap(row[0],row[end]); std::swap(val[0],val[end]); down(0,end); }
}
} // namespace detail

inline MatrixInfo inspect_matrix(const std::string& path) {
    detail::File file(path); return detail::inspect(file);
}
template<class Scalar=double> inline CSC<Scalar> read_csc(const std::string& path,Options o={}) {
    using namespace detail;
    validate(o); constexpr auto d=components<Scalar>();
    File file(path); const auto h=inspect(file); const auto w=h.index_bytes;
    check(h.nnz==0 || h.is_complex==(d==2),"matrix Scalar template does not match file");
    check(file.size<=std::numeric_limits<std::size_t>::max(),"file exceeds address space");
    std::unique_ptr<unsigned char[]> raw(new unsigned char[static_cast<std::size_t>(file.size)]);
    parallel_read(file,raw.get(),0,file.size,o);
    std::vector<offset_type> rp(h.rows+1,0);
    for(offset_type r=0;r<h.rows;++r) {
        const auto count=positive_int(raw.get()+(4+r)*w,w);
        rp[r+1]=add(rp[r],count); check(rp[r+1]<=h.nnz,"invalid row counts");
    }
    check(rp.back()==h.nnz,"row counts do not sum to nnz");
    const auto* ci=raw.get()+(4+h.rows)*w;
    auto* va=raw.get()+(4+h.rows+h.nnz)*w;
    decode_values(va,h.nnz*d,o.threads);
    std::atomic<bool> bad{false};
    #pragma omp parallel for num_threads(o.threads) schedule(static)
    for(offset_type k=0;k<h.nnz;++k) {
        if(be_int(ci+k*w,w)>=h.cols) bad.store(true,std::memory_order_relaxed);
        for(unsigned j=0;j<d;++j)
            if(!std::isfinite(native_double(va+(k*d+j)*8))) bad.store(true,std::memory_order_relaxed);
    }
    check(!bad,"invalid column index or non-finite matrix value");
    CSC<Scalar> out; out.rows=h.rows; out.cols=h.cols;
    out.colptr.assign(h.cols+1,0); out.rowidx.resize(h.nnz); out.values.resize(h.nnz);
    if(h.nnz==0) return out;
    const auto hist_size=mul(h.cols,static_cast<offset_type>(o.threads));
    if(h.nnz<=UINT32_MAX && hist_size<=o.histogram_bytes/sizeof(index_type)) {
        std::vector<index_type> hist(hist_size,0);
        std::vector<offset_type> range(o.threads+1,0); range.back()=h.rows;
        for(int t=1;t<o.threads;++t)
            range[t]=std::lower_bound(rp.begin(),rp.end(),h.nnz/o.threads*t+(h.nnz%o.threads)*t/o.threads)-rp.begin();
        // Logical partitions, rather than physical OpenMP thread ids, remain correct with nested/dynamic teams.
        #pragma omp parallel for num_threads(o.threads) schedule(static)
        for(int t=0;t<o.threads;++t) {
            auto* my=hist.data()+offset_type(t)*h.cols;
            for(auto r=range[t];r<range[t+1];++r)
                for(auto k=rp[r];k<rp[r+1];++k) ++my[be_int(ci+k*w,w)];
        }
        #pragma omp parallel for num_threads(o.threads) schedule(static)
        for(offset_type c=0;c<h.cols;++c)
            for(int t=0;t<o.threads;++t) out.colptr[c+1]+=hist[offset_type(t)*h.cols+c];
        for(offset_type c=0;c<h.cols;++c) out.colptr[c+1]+=out.colptr[c];
        #pragma omp parallel for num_threads(o.threads) schedule(static)
        for(offset_type c=0;c<h.cols;++c) {
            auto next=out.colptr[c];
            for(int t=0;t<o.threads;++t) {
                auto& v=hist[offset_type(t)*h.cols+c]; const auto count=v; v=static_cast<index_type>(next); next+=count;
            }
        }
        #pragma omp parallel for num_threads(o.threads) schedule(static)
        for(int t=0;t<o.threads;++t) {
            auto* my=hist.data()+offset_type(t)*h.cols;
            for(auto r=range[t];r<range[t+1];++r) for(auto k=rp[r];k<rp[r+1];++k) {
                const auto q=my[be_int(ci+k*w,w)]++;
                out.rowidx[q]=static_cast<index_type>(r); out.values[q]=scalar<Scalar>(va+k*d*8);
            }
        }
    } else {
        #pragma omp parallel for num_threads(o.threads) schedule(static)
        for(offset_type k=0;k<h.nnz;++k) {
            const auto c=be_int(ci+k*w,w);
            #pragma omp atomic update
            out.colptr[c+1]++;
        }
        for(offset_type c=0;c<h.cols;++c) out.colptr[c+1]+=out.colptr[c];
        auto cursor=out.colptr;
        #pragma omp parallel for num_threads(o.threads) schedule(dynamic,256)
        for(offset_type r=0;r<h.rows;++r) for(auto k=rp[r];k<rp[r+1];++k) {
            const auto c=be_int(ci+k*w,w); offset_type q;
            #pragma omp atomic capture
            { q=cursor[c]; cursor[c]++; }
            out.rowidx[q]=static_cast<index_type>(r); out.values[q]=scalar<Scalar>(va+k*d*8);
        }
        #pragma omp parallel for num_threads(o.threads) schedule(dynamic,256)
        for(offset_type c=0;c<h.cols;++c) {
            const auto begin=out.colptr[c], len=out.colptr[c+1]-begin;
            if(len>1) heap_sort(out.rowidx.data()+begin,out.values.data()+begin,len);
        }
    }
    check(out.colptr.back()==h.nnz,"CSC count mismatch");
    return out;
}

template<class Scalar=double> inline RHS<Scalar> read_rhs(const std::string& path,Options o={}) {
    using namespace detail;
    validate(o); constexpr auto d=components<Scalar>();
    File file(path); RHS<Scalar> out;
    struct Part { offset_type start,rows; unsigned width; };
    std::vector<Part> parts;
    for(offset_type pos=0;pos<file.size;) {
        const auto w=int_width(file.fd,pos,file.size,1211214);
        unsigned char h[16]{}; pread_exact(file.fd,h,2*w,pos);
        const auto n=positive_int(h+w,w);
        if(parts.empty()) out.rows=n;
        check(n==out.rows,"RHS columns have different lengths");
        const auto begin=add(pos,2*w), bytes=mul(n,d*8);
        check(begin<=file.size && bytes<=file.size-begin,"RHS length/Scalar template mismatch");
        parts.push_back({begin,n,w}); pos=add(begin,bytes);
    }
    check(!parts.empty(),"empty RHS file"); out.cols=parts.size();
    out.values.resize(mul(out.rows,out.cols));
    // Chunked scratch storage bounds extra vector memory to one 8MiB block per logical worker.
    std::atomic<bool> bad{false};
    const auto per_block=std::max<offset_type>(1,o.block_bytes/(d*8));
    const auto blocks=out.rows/per_block+(out.rows%per_block!=0);
    #pragma omp parallel for num_threads(o.threads) schedule(static)
    for(offset_type task=0;task<mul(blocks,out.cols);++task) {
        const auto c=task/blocks, start=(task%blocks)*per_block;
        const auto count=std::min(per_block,out.rows-start);
        try {
            std::vector<unsigned char> buf(count*d*8);
            pread_exact(file.fd,buf.data(),buf.size(),parts[c].start+start*d*8);
            for(offset_type k=0;k<count;++k) {
                for(unsigned j=0;j<d;++j) {
                    auto* p=buf.data()+(k*d+j)*8; auto b=be_int(p,8); std::memcpy(p,&b,8);
                    if(!std::isfinite(native_double(p))) bad.store(true,std::memory_order_relaxed);
                }
                out.values[c*out.rows+start+k]=scalar<Scalar>(buf.data()+k*d*8);
            }
        } catch(...) { bad.store(true,std::memory_order_relaxed); }
    }
    check(!bad,"RHS read failure or non-finite value"); return out;
}
} // namespace petsc8
#endif
