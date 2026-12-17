
// ---- strata-rocm-mi210: CUDA names missing from the gfx906 compat header (Strata v0.2.33) ----------------
// Appended to engine/include/strata/platform/hip_compat/strata_hip.h by docker/Dockerfile. Each one maps a
// CUDA runtime name to the HIP function or constant of the same meaning and signature. Each is guarded, so
// it becomes a no-op once upstream defines it.
#ifndef cudaMemset2DAsync
#define cudaMemset2DAsync hipMemset2DAsync
#endif
#ifndef cudaDeviceGetP2PAttribute
#define cudaDeviceGetP2PAttribute hipDeviceGetP2PAttribute
#endif
#ifndef cudaDevP2PAttrNativeAtomicSupported
#define cudaDevP2PAttrNativeAtomicSupported hipDevP2PAttrNativeAtomicSupported
#endif
#ifndef cudaDeviceGetPCIBusId
#define cudaDeviceGetPCIBusId hipDeviceGetPCIBusId
#endif
#ifndef cudaErrorInvalidValue
#define cudaErrorInvalidValue hipErrorInvalidValue
#endif
#ifndef cudaDevAttrIntegrated
#define cudaDevAttrIntegrated hipDeviceAttributeIntegrated
#endif
