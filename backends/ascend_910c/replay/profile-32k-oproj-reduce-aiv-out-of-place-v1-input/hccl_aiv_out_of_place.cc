#include <cstring>
#include <hccl/hccl.h>
#include <hccl/hccl_comm.h>

extern "C" size_t flagos_hccl_root_info_size() {
    return sizeof(HcclRootInfo);
}

extern "C" int flagos_hccl_root_info(void *bytes) {
    HcclRootInfo info {};
    auto rc = HcclGetRootInfo(&info);
    if (rc == HCCL_SUCCESS) {
        std::memcpy(bytes, &info, sizeof(info));
    }
    return rc;
}

extern "C" int flagos_hccl_aiv_init(const void *bytes, unsigned rank, HcclComm *comm) {
    HcclRootInfo info {};
    std::memcpy(&info, bytes, sizeof(info));
    HcclCommConfig config {};
    HcclCommConfigInit(&config);
    config.hcclOpExpansionMode = 3;
    return HcclCommInitRootInfoConfig(2, &info, rank, &config, comm);
}

extern "C" int flagos_hccl_sum_bf16(void *src, void *dst, uint64_t n, HcclComm comm, aclrtStream stream) {
    return HcclAllReduce(src, dst, n, HCCL_DATA_TYPE_BFP16, HCCL_REDUCE_SUM, comm, stream);
}

extern "C" int flagos_hccl_destroy(HcclComm comm) {
    return HcclCommDestroy(comm);
}
