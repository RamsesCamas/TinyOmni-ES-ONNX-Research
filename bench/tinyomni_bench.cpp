// tinyomni_bench · benchmark nativo de TinyOmni-ES ONNX con la API C++ de ONNX Runtime.
//
// Reproduce exactamente el pipeline de reference.py (las 4 sesiones, el ensamblado y el greedy) sobre los casos de
// golden/, y emite una línea JSON por medición (mediana e IQR de las repeticiones). Es el mismo binario para Android
// (NDK, arm64-v8a, contra la libonnxruntime.so del AAR onnxruntime-android) y para Linux x64 (para validarlo aquí).
//
// Uso:
//   tinyomni_bench pipeline --models DIR --variant q8 --threads 4 [--reps 5 --warmup 2] [--decoder PATH] [--spin 0|1]
//   tinyomni_bench decoder  --decoder PATH --threads 1,2,4 --contexts 216,1725 [--steps 32] [--chunk 0]
//   tinyomni_bench encoders --models DIR --variant q8 --threads 4 [--image PATH] [--audio PATH]
// Antes, en la PC: python bench/prep_data.py <paquete>  (genera <paquete>/bench_data/)

#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <sys/utsname.h>
#include <vector>

using Clock = std::chrono::steady_clock;
static double ms_since(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

// ---------------------------------------------------------------- utilidades
struct Args {
  std::map<std::string, std::string> kv;
  std::string get(const std::string& k, const std::string& d = "") const {
    auto it = kv.find(k);
    return it == kv.end() ? d : it->second;
  }
};
static std::vector<int> int_list(const std::string& s) {
  std::vector<int> v;
  std::stringstream ss(s);
  std::string x;
  while (std::getline(ss, x, ','))
    if (!x.empty()) v.push_back(std::stoi(x));
  return v;
}
static std::vector<int64_t> read_ints(const std::string& path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("no se puede leer " + path);
  std::vector<int64_t> v;
  int64_t x;
  while (f >> x) v.push_back(x);
  return v;
}
static std::string read_cmd(const char* cmd) {
  std::string out;
  FILE* p = popen(cmd, "r");
  if (!p) return out;
  char buf[256];
  while (fgets(buf, sizeof(buf), p)) out += buf;
  pclose(p);
  while (!out.empty() && (out.back() == '\n' || out.back() == '\r')) out.pop_back();
  return out;
}
static std::string json_escape(const std::string& s) {
  std::string o;
  for (char c : s) {
    if (c == '"' || c == '\\') o += '\\';
    if (c == '\n') { o += "\\n"; continue; }
    o += c;
  }
  return o;
}
static double rss_peak_mb() {
  std::ifstream f("/proc/self/status");
  std::string line;
  while (std::getline(f, line))
    if (line.rfind("VmHWM:", 0) == 0) return std::stod(line.substr(6)) / 1024.0;
  return -1;
}
static std::string device_json() {
  utsname u{};
  uname(&u);
  std::string model = read_cmd("getprop ro.product.model 2>/dev/null");
  std::string soc = read_cmd("getprop ro.soc.model 2>/dev/null");
  std::string plat = read_cmd("getprop ro.board.platform 2>/dev/null");
  std::string cpu = read_cmd("grep -m1 -E 'model name|Hardware' /proc/cpuinfo 2>/dev/null | cut -d: -f2");
  std::string parts = read_cmd("grep 'CPU part' /proc/cpuinfo 2>/dev/null | sort | uniq -c | tr -s ' ' | tr '\\n' ';'");
  std::ostringstream o;
  o << "{\"machine\":\"" << u.machine << "\",\"model\":\"" << json_escape(model) << "\",\"soc\":\"" << json_escape(soc)
    << "\",\"platform\":\"" << json_escape(plat) << "\",\"cpu\":\"" << json_escape(cpu) << "\",\"cpu_parts\":\""
    << json_escape(parts) << "\",\"ort\":\"" << Ort::GetVersionString() << "\"}";
  return o.str();
}
struct Stat { double med, q1, q3; };
static Stat stat(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  auto q = [&](double p) { return v[(size_t)std::lround(p * (v.size() - 1))]; };
  return {q(0.5), q(0.25), q(0.75)};
}
static std::string js(const Stat& s) {
  std::ostringstream o;
  o.setf(std::ios::fixed);
  o.precision(2);
  o << "{\"median\":" << s.med << ",\"q1\":" << s.q1 << ",\"q3\":" << s.q3 << "}";
  return o.str();
}

// .npy mínimo: little-endian, C-order; dtypes <f4, |u1, <i8
struct Npy { std::vector<int64_t> shape; std::vector<char> data; std::string descr; };
static Npy load_npy(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("no se puede leer " + path);
  char magic[6]; f.read(magic, 6);
  uint8_t ver[2]; f.read((char*)ver, 2);
  uint32_t hlen = 0;
  if (ver[0] == 1) { uint16_t h; f.read((char*)&h, 2); hlen = h; } else { f.read((char*)&hlen, 4); }
  std::string header(hlen, ' ');
  f.read(&header[0], hlen);
  Npy n;
  auto d0 = header.find("'descr': '") + 10;
  n.descr = header.substr(d0, header.find('\'', d0) - d0);
  auto s0 = header.find('(', header.find("'shape'")) + 1, s1 = header.find(')', s0);
  std::stringstream ss(header.substr(s0, s1 - s0));
  std::string tok;
  while (std::getline(ss, tok, ','))
    if (tok.find_first_of("0123456789") != std::string::npos) n.shape.push_back(std::stoll(tok));
  n.data.assign(std::istreambuf_iterator<char>(f), {});
  return n;
}

// ---------------------------------------------------------------- sesiones
static Ort::Env& env() { static Ort::Env e(ORT_LOGGING_LEVEL_ERROR, "tinyomni_bench"); return e; }

static Ort::SessionOptions make_opts(int threads, int spin) {
  Ort::SessionOptions so;
  so.SetIntraOpNumThreads(threads);
  so.SetInterOpNumThreads(1);
  so.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
  so.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
  if (spin >= 0) so.AddConfigEntry("session.intra_op.allow_spinning", spin ? "1" : "0");
  return so;
}

struct Dec {
  Ort::Session s{nullptr};
  std::vector<std::string> in_names, out_names;
  std::vector<std::vector<int64_t>> in_shapes;
  std::vector<int> past_slot_of_out;  // índice de entrada que alimenta cada salida present_* (-1 si no)
  int logits_idx = -1, next_tok_idx = -1;
  Dec(const std::string& path, int th, int spin) {
    s = Ort::Session(env(), path.c_str(), make_opts(th, spin));
    Ort::AllocatorWithDefaultOptions al;
    for (size_t i = 0; i < s.GetInputCount(); i++) {
      in_names.push_back(s.GetInputNameAllocated(i, al).get());
      in_shapes.push_back(s.GetInputTypeInfo(i).GetTensorTypeAndShapeInfo().GetShape());
    }
    for (size_t i = 0; i < s.GetOutputCount(); i++) out_names.push_back(s.GetOutputNameAllocated(i, al).get());
    for (size_t o = 0; o < out_names.size(); o++) {
      const std::string& n = out_names[o];
      std::string past;
      if (n == "logits") logits_idx = (int)o;
      else if (n == "next_token") next_tok_idx = (int)o;
      else if (n.rfind("present_conv.", 0) == 0) past = "past_conv." + n.substr(13);
      else if (n.rfind("present_recurrent.", 0) == 0) past = "past_recurrent." + n.substr(18);
      else if (n.rfind("present.", 0) == 0) past = "past_key_values." + n.substr(8);
      int slot = -1;
      for (size_t i = 0; i < in_names.size(); i++) if (in_names[i] == past) slot = (int)i;
      past_slot_of_out.push_back(slot);
    }
  }
  int idx(const std::string& n) const {
    for (size_t i = 0; i < in_names.size(); i++) if (in_names[i] == n) return (int)i;
    return -1;
  }
  // estado inicial: tensores de ceros (KV con longitud 0)
  std::vector<Ort::Value> zero_state() {
    Ort::AllocatorWithDefaultOptions al;
    std::vector<Ort::Value> v;
    for (size_t i = 0; i < in_names.size(); i++) {
      if (in_names[i].rfind("past_", 0) != 0) { v.emplace_back(nullptr); continue; }
      std::vector<int64_t> sh = in_shapes[i];
      for (auto& d : sh) if (d < 0) d = (&d == &sh[0]) ? 1 : 0;  // batch=1, longitudes dinámicas=0
      Ort::Value t = Ort::Value::CreateTensor<float>(al, sh.data(), sh.size());
      size_t n = 1;
      for (auto d : sh) n *= (size_t)d;
      if (n) std::memset(t.GetTensorMutableData<float>(), 0, n * sizeof(float));
      v.push_back(std::move(t));
    }
    return v;
  }
};

struct Step { int64_t token; };

// corre el decoder; reemplaza el estado con los present_* (sin copias) y devuelve el argmax
static int64_t g_last_logits_argmax = -1;  // índice argmax de `logits` del último run (para la traza de paridad)

static int64_t dec_run(Dec& d, std::vector<Ort::Value>& inputs, const float* emb, int64_t S, int64_t past_len,
                       const int64_t* pos /*3*S*/) {
  auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  int64_t sh_e[3] = {1, S, 1024}, sh_m[2] = {1, past_len + S}, sh_p[3] = {3, 1, S};
  std::vector<int64_t> mask((size_t)(past_len + S), 1);
  inputs[d.idx("inputs_embeds")] = Ort::Value::CreateTensor<float>(mem, const_cast<float*>(emb), (size_t)(S * 1024), sh_e, 3);
  inputs[d.idx("attention_mask")] = Ort::Value::CreateTensor<int64_t>(mem, mask.data(), mask.size(), sh_m, 2);
  inputs[d.idx("position_ids")] = Ort::Value::CreateTensor<int64_t>(mem, const_cast<int64_t*>(pos), (size_t)(3 * S), sh_p, 3);
  std::vector<const char*> in_c, out_c;
  for (auto& n : d.in_names) in_c.push_back(n.c_str());
  for (auto& n : d.out_names) out_c.push_back(n.c_str());
  auto outs = d.s.Run(Ort::RunOptions{nullptr}, in_c.data(), inputs.data(), inputs.size(), out_c.data(), out_c.size());
  int64_t tok;
  {
    auto& L = outs[d.logits_idx];
    size_t V = L.GetTensorTypeAndShapeInfo().GetElementCount();
    const float* p = L.GetTensorData<float>();
    g_last_logits_argmax = (int64_t)(std::max_element(p, p + V) - p);
  }
  if (d.next_tok_idx >= 0) {
    tok = outs[d.next_tok_idx].GetTensorData<int64_t>()[0];
  } else {
    tok = g_last_logits_argmax;
  }
  for (size_t o = 0; o < outs.size(); o++)
    if (d.past_slot_of_out[o] >= 0) inputs[d.past_slot_of_out[o]] = std::move(outs[o]);
  return tok;
}

// ---------------------------------------------------------------- pipeline (golden)
struct Mode { std::string name; int64_t S, next_pos, ia, ib, aa, ab; std::vector<int64_t> ids, pos; };

static void pipeline(const Args& a) {
  std::string M = a.get("models", "."), var = a.get("variant", "q8"), B = M + "/bench_data/";
  std::string dir = M + "/onnx/" + var + "/";
  std::string dec_path = a.get("decoder", dir + "decoder.onnx");
  int reps = std::stoi(a.get("reps", "5")), warm = std::stoi(a.get("warmup", "2")), spin = std::stoi(a.get("spin", "-1"));
  int max_new = 200;
  std::map<std::string, Mode> modes;
  {
    std::ifstream f(B + "modes.txt");
    Mode m;
    while (f >> m.name >> m.S >> m.next_pos >> m.ia >> m.ib >> m.aa >> m.ab) {
      m.ids = read_ints(B + "ids_" + m.name + ".txt");
      m.pos = read_ints(B + "pos_" + m.name + ".txt");
      modes[m.name] = m;
    }
  }
  std::vector<int64_t> eos = read_ints(B + "eos.txt");
  // generation.txt (v1.1.0): max_new_tokens prefill_chunk ngram count; si no existe, el comportamiento de v1.0.0
  int64_t gen_max = 200, gen_chunk = 0, rs_n = 0, rs_k = 0;
  try {
    auto g = read_ints(B + "generation.txt");
    if (g.size() == 4) { gen_max = g[0]; gen_chunk = g[1]; rs_n = g[2]; rs_k = g[3]; }
  } catch (...) {}
  if (a.kv.count("max_new_tokens")) gen_max = std::stoi(a.get("max_new_tokens"));
  max_new = (int)gen_max;
  std::vector<std::pair<std::string, std::string>> cases;
  {
    std::ifstream f(B + "cases.txt");
    std::string id, mode;
    while (f >> id >> mode) cases.push_back({id, mode});
  }
  std::string dev = device_json();
  for (int th : int_list(a.get("threads", "4"))) {
    auto t0 = Clock::now();
    Ort::Session s_img(env(), (dir + "image_encoder.onnx").c_str(), make_opts(th, spin));
    Ort::Session s_aud(env(), (dir + "audio_encoder.onnx").c_str(), make_opts(th, spin));
    Ort::Session s_emb(env(), (dir + "embed_tokens.onnx").c_str(), make_opts(th, spin));
    Dec dec(dec_path, th, spin);
    double t_load = ms_since(t0);
    auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    const char* n_img_in[] = {"image"}; const char* n_img_out[] = {"image_features"};
    const char* n_aud_in[] = {"pcm"}; const char* n_aud_out[] = {"audio_features"};
    const char* n_emb_in[] = {"input_ids"}; const char* n_emb_out[] = {"inputs_embeds"};
    auto embed = [&](const int64_t* ids, int64_t n) {
      int64_t sh[2] = {1, n};
      auto in = Ort::Value::CreateTensor<int64_t>(mem, const_cast<int64_t*>(ids), (size_t)n, sh, 2);
      return std::move(s_emb.Run(Ort::RunOptions{nullptr}, n_emb_in, &in, 1, n_emb_out, 1)[0]);
    };
    for (auto& c : cases) {
      Mode& m = modes[c.second];
      Npy img = load_npy(M + "/golden/inputs/" + c.first + "/image_u8.npy");
      Npy pcm;
      bool ask = m.aa >= 0;
      if (ask) pcm = load_npy(M + "/golden/inputs/" + c.first + "/pcm.npy");
      std::vector<int64_t> expected;
      try { expected = read_ints(B + "expected_" + var + "_" + c.first + ".txt"); } catch (...) {}
      std::vector<double> T_img, T_aud, T_emb, T_pre, T_ttft, T_dec;
      std::vector<int64_t> toks, last_trace, forced_dev;
      std::vector<std::array<double, 3>> gt;  // traza del golden: argmax, segundo, margen (v1.1.0)
      double tie_margin = 0;
      {
        std::ifstream tf(B + "trace_" + var + "_" + c.first + ".txt");
        double a1, a2, mm;
        while (tf >> a1 >> a2 >> mm) gt.push_back({a1, a2, mm});
        std::ifstream tmf(B + "tie_margin_" + var + ".txt");
        tmf >> tie_margin;
      }
      for (int r = 0; r < warm + reps; r++) {
        auto ts = Clock::now();
        int64_t sh_i[4] = {1, 448, 448, 3};
        auto vi = Ort::Value::CreateTensor<uint8_t>(mem, (uint8_t*)img.data.data(), img.data.size(), sh_i, 4);
        auto fi = s_img.Run(Ort::RunOptions{nullptr}, n_img_in, &vi, 1, n_img_out, 1);
        double ti = ms_since(ts);
        double ta = 0;
        std::vector<Ort::Value> fa;
        if (ask) {
          auto t1 = Clock::now();
          int64_t sh_a[2] = {1, (int64_t)(pcm.data.size() / 4)};
          auto va = Ort::Value::CreateTensor<float>(mem, (float*)pcm.data.data(), pcm.data.size() / 4, sh_a, 2);
          fa = s_aud.Run(Ort::RunOptions{nullptr}, n_aud_in, &va, 1, n_aud_out, 1);
          ta = ms_since(t1);
        }
        auto t2 = Clock::now();
        auto E = embed(m.ids.data(), m.S);
        float* e = E.GetTensorMutableData<float>();
        std::memcpy(e + m.ia * 1024, fi[0].GetTensorData<float>(), (size_t)(m.ib - m.ia) * 1024 * sizeof(float));
        if (ask) std::memcpy(e + m.aa * 1024, fa[0].GetTensorData<float>(), (size_t)(m.ab - m.aa) * 1024 * sizeof(float));
        double te = ms_since(t2);
        auto st = dec.zero_state();
        auto t3 = Clock::now();
        int64_t tok = 0;
        {
          int64_t ch = gen_chunk > 0 ? gen_chunk : m.S, done = 0;
          std::vector<int64_t> posc;
          while (done < m.S) {
            int64_t c = std::min<int64_t>(ch, m.S - done);
            posc.assign((size_t)(3 * c), 0);
            for (int k = 0; k < 3; k++)
              for (int64_t i = 0; i < c; i++) posc[(size_t)(k * c + i)] = m.pos[(size_t)(k * m.S + done + i)];
            tok = dec_run(dec, st, e + done * 1024, c, done, posc.data());
            done += c;
          }
        }
        double tp = ms_since(t3);
        double ttft = ms_since(ts);
        std::vector<int64_t> out, dev_trace;
        dev_trace.push_back(g_last_logits_argmax);
        int64_t total = m.S, p = m.next_pos;
        auto t4 = Clock::now();
        std::map<std::vector<int64_t>, std::vector<size_t>> seen;
        while ((int)out.size() < max_new && std::find(eos.begin(), eos.end(), tok) == eos.end()) {
          out.push_back(tok);
          if (rs_n > 0 && (int64_t)out.size() >= rs_n) {
            std::vector<int64_t> g(out.end() - rs_n, out.end());
            auto& v = seen[g];
            v.push_back(out.size() - (size_t)rs_n);
            if ((int64_t)v.size() == rs_k) { out.resize(v[1]); break; }
          }
          if ((int)out.size() == max_new) break;
          auto E1 = embed(&tok, 1);
          int64_t pos3[3] = {p, p, p};
          tok = dec_run(dec, st, E1.GetTensorData<float>(), 1, total, pos3);
          if (dev_trace.size() < 32) dev_trace.push_back(g_last_logits_argmax);
          total++; p++;
        }
        double td = ms_since(t4);
        if (r == warm + reps - 1 && !gt.empty() && !expected.empty()) {
          // paridad con teacher forcing: se alimentan los tokens del golden y se registra el argmax de cada paso
          auto st2 = dec.zero_state();
          int64_t ch = gen_chunk > 0 ? gen_chunk : m.S, done = 0;
          std::vector<int64_t> posc;
          while (done < m.S) {
            int64_t cc = std::min<int64_t>(ch, m.S - done);
            posc.assign((size_t)(3 * cc), 0);
            for (int k = 0; k < 3; k++)
              for (int64_t i = 0; i < cc; i++) posc[(size_t)(k * cc + i)] = m.pos[(size_t)(k * m.S + done + i)];
            dec_run(dec, st2, e + done * 1024, cc, done, posc.data());
            done += cc;
          }
          forced_dev.assign(1, g_last_logits_argmax);
          int64_t total2 = m.S, p2 = m.next_pos;
          for (size_t k = 0; k < expected.size() && forced_dev.size() < gt.size(); k++) {
            auto Ek = embed(&expected[k], 1);
            int64_t pos3b[3] = {p2, p2, p2};
            dec_run(dec, st2, Ek.GetTensorData<float>(), 1, total2, pos3b);
            forced_dev.push_back(g_last_logits_argmax);
            total2++; p2++;
          }
        }
        if (r >= warm) {
          T_img.push_back(ti); T_aud.push_back(ta); T_emb.push_back(te); T_pre.push_back(tp); T_ttft.push_back(ttft);
          T_dec.push_back(out.size() > 1 ? (out.size() - 1) / (td / 1000.0) : 0.0);
          toks = out;
          last_trace = dev_trace;
        }
      }
      size_t n = std::min<size_t>(32, std::min(toks.size(), expected.size()));
      bool eq32 = !expected.empty() && std::equal(toks.begin(), toks.begin() + n, expected.begin()) &&
                  (toks.size() >= 32 || toks.size() == expected.size());
      // criterio v1.1.0: con teacher forcing, en cada paso el argmax coincide con el del golden, o con su segundo
      // candidato cuando el margen del golden es menor que tie_margin (casi empate)
      long long steps_ok = -1, steps_n = -1, ties = 0;
      if (!gt.empty() && !forced_dev.empty()) {
        steps_ok = 0;
        steps_n = (long long)std::min(gt.size(), forced_dev.size());
        for (long long k = 0; k < steps_n; k++) {
          if ((double)forced_dev[k] == gt[k][0]) steps_ok++;
          else if ((double)forced_dev[k] == gt[k][1] && gt[k][2] < tie_margin) { steps_ok++; ties++; }
        }
      }
      bool forced_ok = steps_n > 0 && steps_ok == steps_n;
      std::printf("{\"mode\":\"pipeline\",\"tag\":\"%s\",\"variant\":\"%s\",\"decoder\":\"%s\",\"case\":\"%s\",\"case_mode\":\"%s\","
                  "\"threads\":%d,\"spin\":%d,\"t_load_ms\":%.1f,\"t_image_ms\":%s,\"t_audio_ms\":%s,\"t_embed_ms\":%s,"
                  "\"t_prefill_ms\":%s,\"ttft_ms\":%s,\"decode_tok_s\":%s,\"prefill_tokens\":%lld,\"decode_tokens\":%zu,"
                  "\"tokens32_equal_golden\":%s,\"forced_ok\":%s,\"forced_steps_ok\":%lld,\"forced_steps\":%lld,\"forced_ties\":%lld,"
                  "\"rss_peak_mb\":%.1f,\"device\":%s}\n",
                  a.get("tag").c_str(), var.c_str(), dec_path.c_str(), c.first.c_str(), c.second.c_str(), th, spin, t_load,
                  js(stat(T_img)).c_str(), js(stat(T_aud)).c_str(), js(stat(T_emb)).c_str(), js(stat(T_pre)).c_str(),
                  js(stat(T_ttft)).c_str(), js(stat(T_dec)).c_str(), (long long)m.S, toks.size(), eq32 ? "true" : "false",
                  forced_ok ? "true" : "false", steps_ok, steps_n, ties, rss_peak_mb(), dev.c_str());
      std::fflush(stdout);
    }
  }
}

// ---------------------------------------------------------------- decoder sintético
static void decoder_bench(const Args& a) {
  std::string path = a.get("decoder");
  int reps = std::stoi(a.get("reps", "5")), warm = std::stoi(a.get("warmup", "2")), spin = std::stoi(a.get("spin", "-1"));
  int steps = std::stoi(a.get("steps", "32")), chunk = std::stoi(a.get("chunk", "0"));
  std::string dev = device_json();
  std::mt19937 rng(0);
  std::normal_distribution<float> nd(0.f, 0.02f);
  for (int th : int_list(a.get("threads", "4"))) {
    auto t0 = Clock::now();
    Dec dec(path, th, spin);
    double t_load = ms_since(t0);
    for (int S : int_list(a.get("contexts", "216,725,1725"))) {
      std::vector<float> e((size_t)S * 1024);
      for (auto& x : e) x = nd(rng);
      std::vector<double> T_pre, T_dec;
      for (int r = 0; r < warm + reps; r++) {
        auto st = dec.zero_state();
        int ch = chunk > 0 ? chunk : S;
        auto t1 = Clock::now();
        int64_t done = 0, tok = 0;
        while (done < S) {
          int64_t c = std::min<int64_t>(ch, S - done);
          std::vector<int64_t> pos(3 * c);
          for (int k = 0; k < 3; k++) for (int64_t i = 0; i < c; i++) pos[k * c + i] = done + i;
          tok = dec_run(dec, st, e.data() + done * 1024, c, done, pos.data());
          done += c;
        }
        double tp = ms_since(t1);
        auto t2 = Clock::now();
        for (int i = 0; i < steps; i++) {
          int64_t pos3[3] = {S + i, S + i, S + i};
          tok = dec_run(dec, st, e.data(), 1, S + i, pos3);
        }
        (void)tok;
        double td = ms_since(t2);
        if (r >= warm) { T_pre.push_back(tp); T_dec.push_back(steps / (td / 1000.0)); }
      }
      std::printf("{\"mode\":\"decoder\",\"tag\":\"%s\",\"decoder\":\"%s\",\"threads\":%d,\"spin\":%d,\"context\":%d,"
                  "\"prefill_chunk\":%d,\"t_load_ms\":%.1f,\"prefill_ms\":%s,\"decode_tok_s\":%s,\"decode_steps\":%d,"
                  "\"rss_peak_mb\":%.1f,\"device\":%s}\n",
                  a.get("tag").c_str(), path.c_str(), th, spin, S, chunk, t_load, js(stat(T_pre)).c_str(),
                  js(stat(T_dec)).c_str(), steps, rss_peak_mb(), dev.c_str());
      std::fflush(stdout);
    }
  }
}

// ---------------------------------------------------------------- encoders
static void encoders_bench(const Args& a) {
  std::string M = a.get("models", "."), var = a.get("variant", "q8");
  std::string img_p = a.get("image", M + "/onnx/" + var + "/image_encoder.onnx");
  std::string aud_p = a.get("audio", M + "/onnx/" + var + "/audio_encoder.onnx");
  int reps = std::stoi(a.get("reps", "5")), warm = std::stoi(a.get("warmup", "2")), spin = std::stoi(a.get("spin", "-1"));
  std::string dev = device_json();
  std::string first_img, first_ask;
  {
    std::ifstream f(M + "/bench_data/cases.txt");
    std::string id, mode;
    while (f >> id >> mode) {
      if (first_img.empty()) first_img = id;
      if (mode == "preguntar" && first_ask.empty()) first_ask = id;
    }
  }
  Npy img = load_npy(M + "/golden/inputs/" + first_img + "/image_u8.npy");
  Npy pcm = load_npy(M + "/golden/inputs/" + first_ask + "/pcm.npy");
  auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  for (int th : int_list(a.get("threads", "4"))) {
    for (int which = 0; which < 2; which++) {
      std::string p = which == 0 ? img_p : aud_p;
      auto t0 = Clock::now();
      Ort::Session s(env(), p.c_str(), make_opts(th, spin));
      double t_load = ms_since(t0);
      std::vector<double> T;
      for (int r = 0; r < warm + reps; r++) {
        auto t1 = Clock::now();
        if (which == 0) {
          int64_t sh[4] = {1, 448, 448, 3};
          auto v = Ort::Value::CreateTensor<uint8_t>(mem, (uint8_t*)img.data.data(), img.data.size(), sh, 4);
          const char* in[] = {"image"}; const char* out[] = {"image_features"};
          s.Run(Ort::RunOptions{nullptr}, in, &v, 1, out, 1);
        } else {
          // el número de muestras lo fija el grafo (480000 = 30 s; 160000 en la candidata de 10 s)
          int64_t n = s.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape()[1];
          if (n <= 0 || n > (int64_t)(pcm.data.size() / 4)) n = (int64_t)(pcm.data.size() / 4);
          int64_t sh[2] = {1, n};
          auto v = Ort::Value::CreateTensor<float>(mem, (float*)pcm.data.data(), (size_t)n, sh, 2);
          const char* in[] = {"pcm"}; const char* out[] = {"audio_features"};
          s.Run(Ort::RunOptions{nullptr}, in, &v, 1, out, 1);
        }
        if (r >= warm) T.push_back(ms_since(t1));
      }
      std::printf("{\"mode\":\"encoder\",\"tag\":\"%s\",\"graph\":\"%s\",\"threads\":%d,\"spin\":%d,\"t_load_ms\":%.1f,"
                  "\"run_ms\":%s,\"rss_peak_mb\":%.1f,\"device\":%s}\n",
                  a.get("tag").c_str(), p.c_str(), th, spin, t_load, js(stat(T)).c_str(), rss_peak_mb(), dev.c_str());
      std::fflush(stdout);
    }
  }
}

// ---------------------------------------------------------------- run: una foto (y una pregunta) cualquiera
// tinyomni_bench run --models DIR --variant q4 --image foto.npy [--pcm pregunta.npy] [--threads 4]
// foto.npy: uint8 [1,448,448,3] RGB; pregunta.npy: float32 [1,N] (N = audio del paquete). Imprime un JSON con los
// tokens (el texto lo decodifica la PC con tokenizer.json), el motivo de parada y los tiempos por etapa.
static void run_one(const Args& a) {
  std::string M = a.get("models", "."), var = a.get("variant", "q4"), B = M + "/bench_data/";
  std::string dir = M + "/onnx/" + var + "/";
  int th = std::stoi(a.get("threads", "4"));
  std::map<std::string, Mode> modes;
  {
    std::ifstream f(B + "modes.txt");
    Mode m;
    while (f >> m.name >> m.S >> m.next_pos >> m.ia >> m.ib >> m.aa >> m.ab) {
      m.ids = read_ints(B + "ids_" + m.name + ".txt");
      m.pos = read_ints(B + "pos_" + m.name + ".txt");
      modes[m.name] = m;
    }
  }
  std::vector<int64_t> eos = read_ints(B + "eos.txt");
  int64_t gen_max = 200, gen_chunk = 0, rs_n = 0, rs_k = 0;
  try {
    auto g = read_ints(B + "generation.txt");
    if (g.size() == 4) { gen_max = g[0]; gen_chunk = g[1]; rs_n = g[2]; rs_k = g[3]; }
  } catch (...) {}
  bool ask = a.kv.count("pcm") > 0;
  Mode& m = modes[ask ? "preguntar" : "describir"];
  Npy img = load_npy(a.get("image"));
  if (img.data.size() != (size_t)448 * 448 * 3) throw std::runtime_error("la foto debe ser uint8 [1,448,448,3]");
  Npy pcm;
  if (ask) pcm = load_npy(a.get("pcm"));
  auto t0 = Clock::now();
  Ort::Session s_img(env(), (dir + "image_encoder.onnx").c_str(), make_opts(th, -1));
  Ort::Session s_emb(env(), (dir + "embed_tokens.onnx").c_str(), make_opts(th, -1));
  std::unique_ptr<Ort::Session> s_aud;
  if (ask) s_aud.reset(new Ort::Session(env(), (dir + "audio_encoder.onnx").c_str(), make_opts(th, -1)));
  Dec dec(dir + "decoder.onnx", th, -1);
  double t_load = ms_since(t0);
  auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  const char* n_img_in[] = {"image"}; const char* n_img_out[] = {"image_features"};
  const char* n_aud_in[] = {"pcm"}; const char* n_aud_out[] = {"audio_features"};
  const char* n_emb_in[] = {"input_ids"}; const char* n_emb_out[] = {"inputs_embeds"};
  auto embed = [&](const int64_t* ids, int64_t n) {
    int64_t sh[2] = {1, n};
    auto in = Ort::Value::CreateTensor<int64_t>(mem, const_cast<int64_t*>(ids), (size_t)n, sh, 2);
    return std::move(s_emb.Run(Ort::RunOptions{nullptr}, n_emb_in, &in, 1, n_emb_out, 1)[0]);
  };
  auto ts = Clock::now();
  int64_t sh_i[4] = {1, 448, 448, 3};
  auto vi = Ort::Value::CreateTensor<uint8_t>(mem, (uint8_t*)img.data.data(), img.data.size(), sh_i, 4);
  auto fi = s_img.Run(Ort::RunOptions{nullptr}, n_img_in, &vi, 1, n_img_out, 1);
  double ti = ms_since(ts), ta = 0;
  std::vector<Ort::Value> fa;
  if (ask) {
    auto t1 = Clock::now();
    int64_t sh_a[2] = {1, (int64_t)(pcm.data.size() / 4)};
    auto va = Ort::Value::CreateTensor<float>(mem, (float*)pcm.data.data(), pcm.data.size() / 4, sh_a, 2);
    fa = s_aud->Run(Ort::RunOptions{nullptr}, n_aud_in, &va, 1, n_aud_out, 1);
    ta = ms_since(t1);
  }
  auto E = embed(m.ids.data(), m.S);
  float* e = E.GetTensorMutableData<float>();
  std::memcpy(e + m.ia * 1024, fi[0].GetTensorData<float>(), (size_t)(m.ib - m.ia) * 1024 * sizeof(float));
  if (ask) std::memcpy(e + m.aa * 1024, fa[0].GetTensorData<float>(), (size_t)(m.ab - m.aa) * 1024 * sizeof(float));
  auto st = dec.zero_state();
  auto t3 = Clock::now();
  int64_t tok = 0, ch = gen_chunk > 0 ? gen_chunk : m.S, done = 0;
  std::vector<int64_t> posc;
  while (done < m.S) {
    int64_t c = std::min<int64_t>(ch, m.S - done);
    posc.assign((size_t)(3 * c), 0);
    for (int k = 0; k < 3; k++)
      for (int64_t i = 0; i < c; i++) posc[(size_t)(k * c + i)] = m.pos[(size_t)(k * m.S + done + i)];
    tok = dec_run(dec, st, e + done * 1024, c, done, posc.data());
    done += c;
  }
  double tp = ms_since(t3), ttft = ms_since(ts);
  std::vector<int64_t> out;
  std::map<std::vector<int64_t>, std::vector<size_t>> seen;
  std::string reason = "max_new_tokens";
  int64_t total = m.S, p = m.next_pos;
  auto t4 = Clock::now();
  while ((int64_t)out.size() < gen_max) {
    if (std::find(eos.begin(), eos.end(), tok) != eos.end()) { reason = "eos"; break; }
    out.push_back(tok);
    if (rs_n > 0 && (int64_t)out.size() >= rs_n) {
      std::vector<int64_t> g(out.end() - rs_n, out.end());
      auto& v = seen[g];
      v.push_back(out.size() - (size_t)rs_n);
      if ((int64_t)v.size() == rs_k) { out.resize(v[1]); reason = "repeticion"; break; }
    }
    if ((int64_t)out.size() == gen_max) break;
    auto E1 = embed(&tok, 1);
    int64_t pos3[3] = {p, p, p};
    tok = dec_run(dec, st, E1.GetTensorData<float>(), 1, total, pos3);
    total++; p++;
  }
  double td = ms_since(t4);
  std::ostringstream toks;
  for (size_t i = 0; i < out.size(); i++) toks << (i ? "," : "") << out[i];
  std::printf("{\"mode\":\"run\",\"case_mode\":\"%s\",\"variant\":\"%s\",\"threads\":%d,\"tokens\":[%s],\"stop_reason\":\"%s\","
              "\"t_load_ms\":%.1f,\"t_image_ms\":%.1f,\"t_audio_ms\":%.1f,\"t_prefill_ms\":%.1f,\"ttft_ms\":%.1f,"
              "\"decode_tok_s\":%.2f,\"prefill_tokens\":%lld,\"rss_peak_mb\":%.1f,\"device\":%s}\n",
              m.name.c_str(), var.c_str(), th, toks.str().c_str(), reason.c_str(), t_load, ti, ta, tp, ttft,
              out.size() > 1 ? (out.size() - 1) / (td / 1000.0) : 0.0, (long long)m.S, rss_peak_mb(), device_json().c_str());
  std::fflush(stdout);
}

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "uso: %s pipeline|decoder|encoders|run --clave valor ...\n", argv[0]);
    return 2;
  }
  Args a;
  for (int i = 2; i + 1 < argc; i += 2) a.kv[std::string(argv[i]).substr(2)] = argv[i + 1];
  std::string mode = argv[1];
  try {
    if (mode == "pipeline") pipeline(a);
    else if (mode == "decoder") decoder_bench(a);
    else if (mode == "encoders") encoders_bench(a);
    else if (mode == "run") run_one(a);
    else { std::fprintf(stderr, "modo desconocido: %s\n", mode.c_str()); return 2; }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "ERROR: %s\n", e.what());
    return 1;
  }
  return 0;
}
