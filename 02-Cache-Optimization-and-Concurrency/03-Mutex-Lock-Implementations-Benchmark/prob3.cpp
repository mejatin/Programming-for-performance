#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <pthread.h>
#include <vector>
#include <numeric>

using std::cerr;
using std::cout;
using std::endl;

using HR = std::chrono::high_resolution_clock;
using HRTimer = HR::time_point;
using std::chrono::duration_cast;
using std::chrono::microseconds;

#define MAX_THREADS 64
#define N (1e6)
#define NUM_THREADS (1)

const size_t CACHE_LINE_SIZE = 64;

// Shared variables
uint64_t var1 = 0, var2 = 0;

// Abstract base class
class LockBase {
public:
  // Pure virtual function
  virtual void acquire(uint16_t tid) = 0;
  virtual void release(uint16_t tid) = 0;
  virtual ~LockBase() = default;
};

typedef struct thr_args {
  uint16_t m_id;
  LockBase* m_lock;
} ThreadArgs;

/** Use pthread mutex to implement lock routines */
class PthreadMutex : public LockBase {
public:
  void acquire(uint16_t tid) override { pthread_mutex_lock(&lock); }
  void release(uint16_t tid) override { pthread_mutex_unlock(&lock); }
  ~PthreadMutex() { pthread_mutex_destroy(&lock); }

private:
  pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
};

class FilterLock : public LockBase {
public:
    FilterLock(uint16_t n) : num_threads(n) {
        level = new PaddedAtomicUInt16[num_threads];
        victim = new PaddedAtomicUInt16[num_threads];
        for (uint16_t i = 0; i < num_threads; ++i) {
            level[i].value.store(0);
        }
    }

    ~FilterLock() {
        delete[] level;
        delete[] victim;
    }

    void acquire(uint16_t tid) override {
        for (uint16_t l = 1; l < num_threads; ++l) {
            level[tid].value.store(l);
            victim[l].value.store(tid);

            bool conflict = true;
            while(conflict) {
                conflict = false;
                for(uint16_t k = 0; k < num_threads; ++k) {
                    if (k != tid && level[k].value.load(std::memory_order_relaxed) >= l) {
                        conflict = true;
                        break;
                    }
                }
                if (!conflict) break;
                if (victim[l].value.load(std::memory_order_relaxed) != tid) break;
            }
        }
    }

    void release(uint16_t tid) override {
        level[tid].value.store(0, std::memory_order_release);
    }

private:
    struct alignas(CACHE_LINE_SIZE) PaddedAtomicUInt16 {
        std::atomic<uint16_t> value;
    };
    uint16_t num_threads;
    PaddedAtomicUInt16* level;
    PaddedAtomicUInt16* victim;
};


class BakeryLock : public LockBase {
public:
    BakeryLock(uint16_t n) : num_threads(n) {
        choosing = new PaddedAtomicBool[num_threads];
        tickets = new PaddedAtomicULong[num_threads];
        for (uint16_t i = 0; i < num_threads; ++i) {
            choosing[i].value.store(false);
            tickets[i].value.store(0);
        }
    }

    ~BakeryLock() {
        delete[] choosing;
        delete[] tickets;
    }

    void acquire(uint16_t tid) override {
        choosing[tid].value.store(true, std::memory_order_relaxed);

        unsigned long max_ticket = 0;
        for (uint16_t i = 0; i < num_threads; ++i) {
            unsigned long current_ticket = tickets[i].value.load(std::memory_order_relaxed);
            if (current_ticket > max_ticket) {
                max_ticket = current_ticket;
            }
        }
        tickets[tid].value.store(max_ticket + 1, std::memory_order_relaxed);

        choosing[tid].value.store(false, std::memory_order_release);

        for (uint16_t j = 0; j < num_threads; ++j) {
            if (j == tid) continue;

            while (choosing[j].value.load(std::memory_order_acquire)) {}

            while (tickets[j].value.load(std::memory_order_acquire) != 0 &&
                   ((tickets[j].value.load(std::memory_order_relaxed) < tickets[tid].value.load(std::memory_order_relaxed)) ||
                    (tickets[j].value.load(std::memory_order_relaxed) == tickets[tid].value.load(std::memory_order_relaxed) && j < tid))) {
            }
        }
    }

    void release(uint16_t tid) override {
        tickets[tid].value.store(0, std::memory_order_release);
    }

private:
    struct alignas(CACHE_LINE_SIZE) PaddedAtomicBool {
        std::atomic<bool> value;
    };
    struct alignas(CACHE_LINE_SIZE) PaddedAtomicULong {
        std::atomic<unsigned long> value;
    };
    uint16_t num_threads;
    PaddedAtomicBool* choosing;
    PaddedAtomicULong* tickets;
};


class SpinLock : public LockBase {
public:
  void acquire(uint16_t tid) override {
    bool expected = false;
    while (!flag.compare_exchange_weak(expected, true, std::memory_order_acquire, std::memory_order_relaxed)) {
        expected = false;
    }
  }
  void release(uint16_t tid) override {
    flag.store(false, std::memory_order_release);
  }

private:
  std::atomic<bool> flag{false};
};


class TicketLock : public LockBase {
public:
  void acquire(uint16_t tid) override {
    const uint64_t my_ticket = next_ticket.fetch_add(1, std::memory_order_relaxed);
    while (now_serving.load(std::memory_order_acquire) != my_ticket) {
    }
  }
  void release(uint16_t tid) override {
    uint64_t current = now_serving.load(std::memory_order_relaxed);
    now_serving.store(current + 1, std::memory_order_release);
  }

private:
  std::atomic<uint64_t> next_ticket{0};
  std::atomic<uint64_t> now_serving{0};
};


class ArrayQLock : public LockBase {
public:
    ArrayQLock(uint16_t n) : num_threads(n) {
        flags = new PaddedAtomicBool[num_threads];
        for(uint16_t i = 1; i < num_threads; ++i) {
            flags[i].value.store(false);
        }
        flags[0].value.store(true);
    }

    ~ArrayQLock() {
        delete[] flags;
    }

    void acquire(uint16_t tid) override {
        my_slot = tail.fetch_add(1, std::memory_order_relaxed) % num_threads;
        while (!flags[my_slot].value.load(std::memory_order_acquire)) {
        }
    }

    void release(uint16_t tid) override {
        flags[my_slot].value.store(false, std::memory_order_relaxed);
        flags[(my_slot + 1) % num_threads].value.store(true, std::memory_order_release);
    }
private:
    struct alignas(CACHE_LINE_SIZE) PaddedAtomicBool {
        std::atomic<bool> value;
    };
    uint16_t num_threads;
    PaddedAtomicBool* flags;
    alignas(CACHE_LINE_SIZE) std::atomic<uint32_t> tail{0};
    static thread_local uint32_t my_slot;
};
thread_local uint32_t ArrayQLock::my_slot;


/** Estimate the time taken */
std::atomic_uint64_t total_time_us = 0;

inline void critical_section() {
  var1++;
  var2--;
}

/** Sync threads at the start to maximize contention */
pthread_barrier_t g_barrier;

void* thrBody(void* arguments) {
  ThreadArgs* tmp = static_cast<ThreadArgs*>(arguments);

  // Wait for all other threads to launch before proceeding.
  pthread_barrier_wait(&g_barrier);

  HRTimer start = HR::now();
  for (int i = 0; i < N; i++) {
    tmp->m_lock->acquire(tmp->m_id);
    critical_section();
    tmp->m_lock->release(tmp->m_id);
  }
  HRTimer end = HR::now();
  auto duration = duration_cast<microseconds>(end - start).count();

  total_time_us.fetch_add(duration);
  pthread_exit(NULL);
  return nullptr;
}

void run_benchmark(const char* lock_name, LockBase* lock_obj) {
    void* status;
    var1 = 0;
    var2 = (uint64_t)(N * NUM_THREADS + 1);
    total_time_us.store(0);

    int error = pthread_barrier_init(&g_barrier, NULL, NUM_THREADS);
    if (error != 0) {
        cerr << "Error in barrier init.\n";
        exit(EXIT_FAILURE);
    }

    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_JOINABLE);

    pthread_t tid[NUM_THREADS];
    ThreadArgs args[NUM_THREADS] = {{0}};

    for (uint16_t i = 0; i < NUM_THREADS; ++i) {
        args[i].m_id = i;
        args[i].m_lock = lock_obj;
        error = pthread_create(&tid[i], &attr, thrBody, (void*)(args + i));
        if (error != 0) {
            cerr << "\nThread cannot be created : " << strerror(error) << "\n";
            exit(EXIT_FAILURE);
        }
    }

    for (uint16_t i = 0; i < NUM_THREADS; ++i) {
        error = pthread_join(tid[i], &status);
        if (error) {
            cerr << "ERROR: return code from pthread_join() is " << error << "\n";
            exit(EXIT_FAILURE);
        }
    }

    assert(var1 == (uint64_t)(N * NUM_THREADS) && var2 == 1);
    cout << lock_name << ": Total time for " << NUM_THREADS << " threads (us): " << total_time_us << endl;

    pthread_barrier_destroy(&g_barrier);
    pthread_attr_destroy(&attr);
    delete lock_obj;
}


int main(int argc, char *argv[]) {
  if (NUM_THREADS > MAX_THREADS) {
      cerr << "NUM_THREADS exceeds MAX_THREADS. Please increase MAX_THREADS and recompile." << endl;
      return EXIT_FAILURE;
  }

  cout << "Running with NUM_THREADS = " << NUM_THREADS << " and N = " << N << endl;

  run_benchmark("Pthread Mutex", new PthreadMutex());
  run_benchmark("Spin Lock", new SpinLock());
  run_benchmark("Ticket Lock", new TicketLock());
  run_benchmark("Bakery Lock", new BakeryLock(NUM_THREADS));
  run_benchmark("Filter Lock", new FilterLock(NUM_THREADS));
  run_benchmark("Array Q Lock", new ArrayQLock(NUM_THREADS));

  pthread_exit(NULL);
}
