// Local forward policies only need two squared distances. A topology-aware rule
// can instead dispatch a separate selection pass in selection.cuh.
struct ForwardOcclusion {
    float factor;
    __device__ bool rejects(float between_candidates, float distance_to_source) const {
        return between_candidates * factor < distance_to_source;
    }
};
