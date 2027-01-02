#include "UmaKernel.h"
#include "openmm/Kernel.h"
#include "openmm/OpenMMException.h"
#include "openmm/internal/ForceImpl.h"
#include "openmm/serialization/SerializationNode.h"
#include "openmm/serialization/SerializationProxy.h"
#include <array>
#include <charconv>
#include <fstream>
#include <memory>
#include <set>

#ifdef __APPLE__
#include <CommonCrypto/CommonDigest.h>
#else
#include <openssl/evp.h>
#endif

using namespace OpenMM;

namespace netero {
namespace {

// The model is deliberately external to System XML. Verify its identity at
// Context creation too, including after deserialize(), clone() or reinitialize().
std::string modelHash(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file)
        throw OpenMMException("Cannot open UMA model: " + path);
    std::array<char, 65536> buffer;
    std::array<unsigned char, 32> bytes;
#ifdef __APPLE__
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
#else
    std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> ctx(EVP_MD_CTX_new(), EVP_MD_CTX_free);
    if (!ctx || EVP_DigestInit_ex(ctx.get(), EVP_sha256(), nullptr) != 1)
        throw OpenMMException("Cannot initialize UMA model hash");
#endif
    while (file.read(buffer.data(), buffer.size()) || file.gcount() != 0) {
#ifdef __APPLE__
        CC_SHA256_Update(&ctx, buffer.data(), static_cast<CC_LONG>(file.gcount()));
#else
        if (EVP_DigestUpdate(ctx.get(), buffer.data(), file.gcount()) != 1)
            throw OpenMMException("Cannot hash UMA model");
#endif
    }
    if (!file.eof())
        throw OpenMMException("Cannot read UMA model: " + path);
#ifdef __APPLE__
    CC_SHA256_Final(bytes.data(), &ctx);
#else
    if (EVP_DigestFinal_ex(ctx.get(), bytes.data(), nullptr) != 1)
        throw OpenMMException("Cannot finalize UMA model hash");
#endif
    std::string digest;
    for (auto byte : bytes) {
        constexpr char hex[] = "0123456789abcdef";
        digest += hex[byte >> 4];
        digest += hex[byte & 15];
    }
    return digest;
}

class UmaForceImpl final : public ForceImpl {
public:
    explicit UmaForceImpl(const UmaForce& owner) : owner(owner) {}
    const UmaForce& getOwner() const override { return owner; }
    void updateContextState(ContextImpl&, bool&) override {}
    std::map<std::string, double> getDefaultParameters() override { return {}; }
    std::vector<std::string> getKernelNames() override { return {UmaKernel::Name()}; }
    void initialize(ContextImpl& context) override {
        // CUDA may wrap molecules independently when sorting a periodic
        // system. The raw positions would then be wrong for nonperiodic UMA.
        if (!owner.usesPeriodicBoundaryConditions() && context.getSystem().usesPeriodicBoundaryConditions())
            throw OpenMMException("Periodic MM cannot be combined with nonperiodic UMA");
        for (int i = 0; i < owner.getNumParticles(); ++i)
            if (owner.getParticle(i) >= context.getSystem().getNumParticles())
                throw OpenMMException("UMA particle is outside the System");
        if (modelHash(owner.getModelPath()) != owner.getModelSha256())
            throw OpenMMException("UMA model SHA-256 mismatch: " + owner.getModelPath());
        kernel = context.getPlatform().createKernel(UmaKernel::Name(), context);
        implementation().initialize(context.getSystem(), owner);
    }
    double calcForcesAndEnergy(ContextImpl& context, bool forces, bool energy, int groups) override {
        if ((!forces && !energy) || !(static_cast<unsigned int>(groups) & (1u << owner.getForceGroup())))
            return 0;
        return implementation().execute(context, forces, energy);
    }
    UmaKernel& implementation() { return kernel.getAs<UmaKernel>(); }

private:
    const UmaForce& owner;
    Kernel kernel;
};

class UmaProxy final : public SerializationProxy {
public:
    UmaProxy() : SerializationProxy("NeteroUmaForce") {}
    void serialize(const void* object, SerializationNode& node) const override {
        auto& force = *static_cast<const UmaForce*>(object);
        node.setIntProperty("version", 2).setStringProperty("name", force.getName())
            .setStringProperty("mathMode", force.getMathMode())
            .setIntProperty("chunkSize", force.getChunkSize())
            .setIntProperty("geometryCacheMiB", force.getGeometryCacheMiB())
            .setIntProperty("forceGroup", force.getForceGroup())
            .setStringProperty("model", force.getModelPath())
            .setStringProperty("sha256", force.getModelSha256())
            .setStringProperty("task", force.getTask()).setIntProperty("charge", force.getCharge())
            .setIntProperty("spin", force.getSpin())
            .setBoolProperty("periodic", force.usesPeriodicBoundaryConditions())
            .setBoolProperty("graph", force.getUseGraph()).setStringProperty("backend", force.getBackend());
        auto& particles = node.createChildNode("Selection");
        for (int i = 0; i < force.getNumParticles(); ++i)
            particles.createChildNode("Atom").setIntProperty("particle", force.getParticle(i))
                .setIntProperty("z", force.getAtomicNumber(i));
    }
    void* deserialize(const SerializationNode& node) const override {
        if (node.getIntProperty("version") != 2 || node.getStringProperty("sha256").size() != 64)
            throw OpenMMException("Invalid NeteroUmaForce XML version or model digest");
        // Older v2 documents omitted this setting. Reject malformed values
        // rather than silently truncating a non-integral or oversized budget.
        const auto text = node.getStringProperty("geometryCacheMiB", "256");
        int cacheMiB;
        const char* end = text.data() + text.size();
        const auto parsed = std::from_chars(text.data(), end, cacheMiB);
        if (parsed.ec != std::errc{} || parsed.ptr != end)
            throw OpenMMException("Invalid UMA geometry cache budget in XML");
        std::vector<int> numbers, particles;
        for (const auto& atom : node.getChildNode("Selection").getChildren()) {
            particles.push_back(atom.getIntProperty("particle"));
            numbers.push_back(atom.getIntProperty("z"));
        }
        auto force = std::make_unique<UmaForce>(
            node.getStringProperty("model"), numbers, particles, node.getStringProperty("task"),
            node.getIntProperty("charge"), node.getIntProperty("spin"), node.getBoolProperty("periodic"),
            node.getBoolProperty("graph"), node.getStringProperty("backend"), node.getStringProperty("sha256"),
            node.getStringProperty("mathMode"), node.getIntProperty("chunkSize"), cacheMiB);
        force->setForceGroup(node.getIntProperty("forceGroup"));
        force->setName(node.getStringProperty("name"));
        return force.release();
    }
};

} // namespace

void registerUmaProxy() {
    SerializationProxy::registerProxy(typeid(UmaForce), new UmaProxy());
}

UmaForce::UmaForce(const std::string& modelPath, const std::vector<int>& atomicNumbers,
                   const std::vector<int>& particles, const std::string& task, int charge,
                   int spin, bool periodic, bool graph, const std::string& backend,
                   const std::string& sha256, const std::string& mathMode, int chunkSize,
                   int geometryCacheMiB)
    : path(modelPath), digest(sha256), task(task), backend(backend), mathMode(mathMode),
      atomicNumbers(atomicNumbers), particles(particles), charge(charge), spin(spin),
      chunkSize(chunkSize), geometryCacheMiB(geometryCacheMiB), periodic(periodic), graph(graph) {
    if (particles.empty() || particles.size() != atomicNumbers.size())
        throw OpenMMException("Provide one atomic number for each selected UMA particle");
    if (task.empty() || spin < 0 || spin > 100 || charge < -100 || charge > 100)
        throw OpenMMException("Invalid UMA task, charge or spin");
    if (backend != "custom" && backend != "cublaslt" && backend != "cutlass")
        throw OpenMMException("Unknown UMA matrix backend: " + backend);
    if (mathMode != "fp32" && mathMode != "tf32" && mathMode != "ozaki")
        throw OpenMMException("Expected UMA math mode fp32, tf32 or ozaki");
    if (mathMode != "fp32" && backend != "cublaslt")
        throw OpenMMException("Explicit tf32 or ozaki requires the cublaslt backend");
    if (chunkSize != 512 && chunkSize != 1024 && chunkSize != 2048 && chunkSize != 4096)
        throw OpenMMException("Expected UMA chunk size 512, 1024, 2048 or 4096");
    if (geometryCacheMiB < 0)
        throw OpenMMException("Expected a nonnegative UMA geometry cache budget in MiB");
    std::set<int> seen;
    for (size_t i = 0; i < particles.size(); ++i) {
        if (particles[i] < 0 || !seen.insert(particles[i]).second)
            throw OpenMMException("Invalid or duplicate UMA particle");
        if (atomicNumbers[i] < 1 || atomicNumbers[i] > 118)
            throw OpenMMException("Invalid UMA atomic number");
    }
    if (digest.empty())
        digest = modelHash(path);
    setName("NeteroUmaForce");
}

ForceImpl* UmaForce::createImpl() const { return new UmaForceImpl(*this); }

long long UmaForce::getGraphCaptures(Context& context) const {
    return dynamic_cast<UmaForceImpl&>(getImplInContext(context)).implementation().captures();
}

long long UmaForce::getGraphReplays(Context& context) const {
    return dynamic_cast<UmaForceImpl&>(getImplInContext(context)).implementation().replays();
}

long long UmaForce::getGraphRecaptures(Context& context) const {
    return dynamic_cast<UmaForceImpl&>(getImplInContext(context)).implementation().recaptures();
}

long long UmaForce::getFallbackCount(Context& context) const {
    return dynamic_cast<UmaForceImpl&>(getImplInContext(context)).implementation().fallbacks();
}

long long UmaForce::getSeparateBiasCount(Context& context) const {
    return dynamic_cast<UmaForceImpl&>(getImplInContext(context)).implementation().separateBiasCount();
}

long long UmaForce::getGeometryCacheBytes(Context& context) const {
    return dynamic_cast<UmaForceImpl&>(getImplInContext(context)).implementation().geometryCacheBytes();
}

long long UmaForce::getGeometryCachedChunks(Context& context) const {
    return dynamic_cast<UmaForceImpl&>(getImplInContext(context)).implementation().geometryCachedChunks();
}

long long UmaForce::getGeometryBuildCount(Context& context) const {
    return dynamic_cast<UmaForceImpl&>(getImplInContext(context)).implementation().geometryBuildCount();
}

long long UmaForce::getGeometryReuseCount(Context& context) const {
    return dynamic_cast<UmaForceImpl&>(getImplInContext(context)).implementation().geometryReuseCount();
}

long long UmaForce::getHostSyncCount(Context& context) const {
    return dynamic_cast<UmaForceImpl&>(getImplInContext(context)).implementation().syncs();
}

long long UmaForce::getEdgeCount(Context& context) const {
    return dynamic_cast<UmaForceImpl&>(getImplInContext(context)).implementation().edges();
}

std::string UmaForce::getEdgeCheckpointing(Context& context) const {
    return dynamic_cast<UmaForceImpl&>(getImplInContext(context)).implementation().edgeCheckpointing();
}

std::string UmaForce::getGemmPlanSummary(Context& context) const {
    return dynamic_cast<UmaForceImpl&>(getImplInContext(context)).implementation().gemmPlanSummary();
}

int UmaForce::getReorderedParticleCount(Context& context) const {
    return dynamic_cast<UmaForceImpl&>(getImplInContext(context)).implementation().reordered(*this);
}

} // namespace netero
