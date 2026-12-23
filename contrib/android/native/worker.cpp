// A foreground Android session embeds the ordinary CPU worker. Only this
// calling thread talks to Java. Service threads read the live memory grant.
#include "host/ComputeIdentity.hpp"
#include "host/ComputePool.hpp"
#include "host/ComputeWorker.hpp"

#include <jni.h>
#include <sys/auxv.h>
#ifdef __aarch64__
#include <asm/hwcap.h>
#else
#include <cpuid.h>
#endif
#include <atomic>
#include <chrono>
#include <thread>

namespace
{
using namespace group_grow;
using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;

std::string text(JNIEnv* env, jstring value)
{
    const char* bytes = env->GetStringUTFChars(value, nullptr);
    if (!bytes) throw std::bad_alloc();
    std::string result(bytes);
    env->ReleaseStringUTFChars(value, bytes);
    return result;
}

void fail(JNIEnv* env, std::exception const& error)
{
    if (env->ExceptionCheck()) return;
    // A peer diagnostic is not necessarily modified UTF-8.
    std::string message(error.what());
    if (message.size() > 320) message.resize(320);
    for (auto& c : message) if (c < 32 || c > 126) c = ' ';
    env->ThrowNew(env->FindClass("java/io/IOException"), message.c_str());
}

struct Session
{
    JNIEnv* env;
    jobject instance;
    jclass type = env->GetObjectClass(instance);
    jmethodID available = env->GetMethodID(type, "headroom", "()J");

    uint64_t headroom() const
    {
        auto value = env->CallLongMethod(instance, available);
        if (env->ExceptionCheck()) throw std::runtime_error("Device check failed.");
        return value > 0 ? uint64_t(value) : 0;
    }
};

void check_cpu()
{
#ifdef __aarch64__
    if (!(getauxval(AT_HWCAP) & HWCAP_AES))
#else
    unsigned a, b, c, d;
    constexpr unsigned required = bit_AES | bit_SSE4_1 | bit_SSSE3;
    if (!__get_cpuid(1, &a, &b, &c, &d) || (c & required) != required)
#endif
        throw std::runtime_error("This CPU lacks the instructions needed for plotting. You can still watch the pool.");
}

pool::PoolIdentity enrolled(std::string const& directory)
{
    auto member = pool::load_pool(directory);
    if (!member) throw std::runtime_error("Pair with the computer first.");
    if (member->certificate_expired || member->authority_expired)
        throw std::runtime_error("Membership expired. Forget this pool and pair again.");
    member->tls.timeout_ms = 5000;
    return std::move(*member);
}

pool::Endpoint endpoint(pool::PoolIdentity const& member)
{
    auto broker = pool::parse_endpoint(member.defaults.broker);
    broker.server_name = member.server_name;
    return broker;
}

std::string worker_label(pool::PoolIdentity const& member)
{
    // Android reports "localhost" on many devices. Distinguish phones by
    // their public pool node ID without sharing a device or account name.
    return "android-" + member.node_id.substr(0, 8);
}
} // namespace

extern "C" JNIEXPORT jstring JNICALL
Java_org_xchplot2_switchboard_Worker_saved(JNIEnv* env, jclass, jstring directory)
try
{
    auto member = pool::load_pool(text(env, directory));
    if (!member) return nullptr;
    return env->NewStringUTF((member->defaults.broker + " " + member->pool_id + " " + worker_label(*member)).c_str());
}
catch (std::exception const& e) { fail(env, e); return nullptr; }

extern "C" JNIEXPORT void JNICALL
Java_org_xchplot2_switchboard_Worker_pair(JNIEnv* env, jobject instance, jstring path, jstring endpointText)
try
{
    Session session{env, instance};
    auto const directory = text(env, path);
    if (pool::load_pool(directory)) throw std::runtime_error("Forget the previous pool before pairing again.");
    pool::ComputeDefaults defaults;
    defaults.discovery = false;
    defaults.join_policy = pool::PairingPolicy::Approve;
    defaults.broker = text(env, endpointText);
    auto broker = pool::parse_endpoint(defaults.broker);
    if (!pool::numeric_host(broker.host)) throw std::runtime_error("Enter a LAN address and broker port.");
    auto channel = pool::Channel::connect_pairing(broker, {}, Clock::now() + 5s);
    pool::Enrollment enrollment{broker, "Android", "worker", Clock::now() + 5min};
    enrollment.cancelled = [&] { return !session.headroom(); };
    auto notify = env->GetMethodID(session.type, "approval", "(Ljava/lang/String;Ljava/lang/String;ZJ)V");
    enrollment.pending = [&](auto const& request, auto const& code, bool, uint64_t seconds)
    {
        bool const manual = request.policy == pool::PairingPolicy::Code;
        env->CallVoidMethod(instance, notify, env->NewStringUTF(request.pool_id.c_str()),
            env->NewStringUTF((manual ? code : request.reference).c_str()), jboolean(manual), jlong(seconds));
        if (env->ExceptionCheck()) throw std::runtime_error("Unable to display enrollment.");
    };
    enrollment.join(std::move(channel), directory, defaults);
}
catch (std::exception const& e) { fail(env, e); }

extern "C" JNIEXPORT void JNICALL
Java_org_xchplot2_switchboard_Worker_watch(JNIEnv* env, jobject instance, jstring directory)
try
{
    Session session{env, instance};
    auto member = enrolled(text(env, directory));
    pool::BrokerClient client(endpoint(member), member.tls, 1);
    auto report = env->GetMethodID(session.type, "pool", "(JJJJJJ)V");
    pool::StatusRequest query; query.limit = 1; query.performance = true;
    while (session.headroom())
    {
        auto const page = client.status(query);
        auto const& totals = page.performance;
        env->CallVoidMethod(instance, report, jlong(page.workers), jlong(page.running), jlong(page.queued),
            totals ? jlong(totals->members) : jlong(-1), totals ? jlong(totals->chunks) : jlong(-1),
            totals ? jlong(totals->output_bytes) : jlong(-1));
        if (env->ExceptionCheck()) return;
        for (int i = 0; i < 10 && session.headroom(); ++i) std::this_thread::sleep_for(200ms);
    }
}
catch (std::exception const& e) { fail(env, e); }

extern "C" JNIEXPORT void JNICALL
Java_org_xchplot2_switchboard_Worker_lend(JNIEnv* env, jobject instance, jstring directory,
                                          jint threads, jint budgetMiB)
try
{
    check_cpu();
    Session session{env, instance};
    auto member = enrolled(text(env, directory));
    if (threads < 1 || threads > 2 || (budgetMiB != 512 && budgetMiB != 3584))
        throw std::invalid_argument("Invalid phone resource allowance.");
    std::atomic<uint64_t> headroom{session.headroom()};
    if (headroom < (uint64_t(budgetMiB) << 20))
        throw std::runtime_error("Free some memory on this phone and try again.");
    WorkerConfig config;
    config.host_label = worker_label(member);
    config.broker = endpoint(member);
    config.server_name = member.server_name;
    config.tls = member.tls;
    auto local = pool::local_address(config.broker, Clock::now() + 3s);
    if (local.empty()) throw std::runtime_error("No route to the broker. Check Wi-Fi.");
    // Bind the return path to just this interface. The controller initiates
    // bulk transfers. Its TLS identity must be a member of the selected pool.
    config.listen = {local, 18445, member.server_name};
    config.capacity = {uint32_t(threads), 1, uint64_t(budgetMiB) << 20, 0};
    config.max_batch_members = 1;
    config.max_brokers = 1;
    config.broker_refresh_parallelism = 1;
    config.max_task_bytes = 4ULL << 20;
    config.task_timeout_ms = 15 * 60 * 1000;
    config.available_resources = [&, threads](uint32_t)
    {
        auto bytes = headroom.load();
        return pool::Resources{bytes ? uint32_t(threads) : 0u, 1, bytes, 0};
    };
    WorkerService worker(std::move(config));
    auto progress = env->GetMethodID(session.type, "progress", "(ZZJJJJJJ)V");
    if (!session.headroom()) return;
    worker.start();
    auto lastContact = Clock::now();
    while (auto bytes = session.headroom())
    {
        headroom.store(bytes);
        auto const status = worker.status();
        if (status.healthy_brokers) lastContact = Clock::now();
        else if (Clock::now() - lastContact > 15s)
            throw std::runtime_error("Broker unavailable. Check Wi-Fi and restart lending when it returns.");
        auto const& p = *status.progress;
        env->CallVoidMethod(instance, progress, jboolean(status.healthy_brokers != 0),
            jboolean(status.admission == pool::WorkerAdmission::Accepting),
            jlong(p.active_members()), jlong(p.active_chunks()), jlong(p.sent_cpu_members),
            jlong(p.sent_chunks), jlong(p.sent_bytes), jlong(p.failed_tasks));
        if (env->ExceptionCheck()) return;
        std::this_thread::sleep_for(250ms);
    }
    headroom.store(0);
    worker.stop();
}
catch (std::exception const& e) { fail(env, e); }
