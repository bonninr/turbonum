// Reads the instructions that follow the one that called a ufunc.
//
// In a * b + c the interpreter puts a * b on its stack and hands it to the
// addition: no other code gets to see it. When that is certain, the product
// need not be computed on its own. It is certain if
//  - the instruction that runs now has its operands on the interpreter's stack
//    and they are the very arguments of this call, so that the result goes
//    back onto that stack and nowhere else;
//  - from there to the instruction that takes the result there are only
//    instructions that read variables, make slices, and calculate with plain
//    arrays and numbers. The variables are looked up to see that they are.
// Everything else counts as "no", and the result is then computed at once.
#include "ahead.h"

#define NO_IMPORT_ARRAY
#define PY_ARRAY_UNIQUE_SYMBOL turbonum_array
#include <numpy/arrayobject.h>
#include <numpy/ufuncobject.h>

#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "chain.h"

namespace turbo {
namespace {
int g_why = 0;
bool no(int reason) {
  g_why = reason;
  return false;
}
}  // namespace

int why() { return g_why; }

#if PY_VERSION_HEX >= 0x030D0000 && PY_VERSION_HEX < 0x030E0000 && !defined(Py_GIL_DISABLED)

namespace {

// The interpreter's frame in Python 3.13.
struct Frame {
  PyObject* code;
  Frame* previous;
  PyObject* function;
  PyObject* globals;
  PyObject* builtins;
  PyObject* locals;
  PyFrameObject* object;
  const std::uint16_t* at;  // an instruction and its argument, a byte each
  int top;
  std::uint16_t return_offset;
  char owner;
  PyObject* slots[1];  // variables, then the stack
};

enum Op : std::uint8_t {
  other, binary_op, compare_op, unary_negative, unary_invert, call, call_kw, load_fast, load_fast_two, load_const, load_global, load_name,
  load_deref, load_attr, push_null, build_slice, build_tuple, binary_subscr, binary_slice, store_subscr, store_slice, nop, extended
};

Op g_ops[256] = {};
std::uint8_t g_caches[256] = {};
int g_jump[256] = {};  // 1 forward, -1 backward, 2 forward and never on, -2 backward and never on, 3 ends
bool g_known = false;

// Something the stack will hold, and what it has to be for the plan to work.
struct Thing {
  enum From : std::uint8_t { result, value, index, null, local, cell, global, name, stack, method } from = value;
  int place = 0;
  std::vector<PyObject*> path;  // attributes on the way to it; the code object keeps their names
};
enum class Must : std::uint8_t { value, array, index, ufunc, null, type };
struct Need {
  Thing thing;
  Must must;
  int inputs = 0;
};

struct Plan {
  Op op = other;
  int depth = -1, count = 0;
  bool possible = false;
  std::vector<Need> needs;
};

struct Unit {
  Op op;
  int arg, next;
};

struct Code {
  std::vector<std::uint8_t> bytes;
  std::vector<int> depth;  // of the stack before each instruction, -1: not reached
  std::vector<int> line;
  std::unordered_map<int, Plan> plans;
};

// Never destroyed: they hold references to code objects.
std::unordered_map<PyObject*, std::unique_ptr<Code>>& codes() {
  static auto* all = new std::unordered_map<PyObject*, std::unique_ptr<Code>>;
  return *all;
}

int units(const Code& c) { return static_cast<int>(c.bytes.size() / 2); }

Unit unit_at(const Code& c, int at) {
  int arg = 0;
  while (at < units(c)) {
    const std::uint8_t op = c.bytes[static_cast<std::size_t>(2 * at)];
    arg = arg << 8 | c.bytes[static_cast<std::size_t>(2 * at + 1)];
    if (g_ops[op] != extended) return {g_ops[op], arg, at + 1 + g_caches[op]};
    ++at;
  }
  return {other, 0, at};
}

// How deep the stack is before every instruction, along all ways through the code.
void find_depths(PyCodeObject* code, Code& c) {
  c.depth.assign(static_cast<std::size_t>(units(c)), -1);
  std::vector<std::pair<int, int>> open{{0, 0}};
  // Where an exception goes: start, length, target and depth, in 6 bits a byte.
  if (PyBytes_Check(code->co_exceptiontable)) {
    const auto* p = reinterpret_cast<const std::uint8_t*>(PyBytes_AS_STRING(code->co_exceptiontable));
    const auto* end = p + PyBytes_GET_SIZE(code->co_exceptiontable);
    const auto number = [&] {
      int v = p < end ? *p & 63 : 0;
      while (p < end && *p & 64) {
        ++p;
        v = v << 6 | (p < end ? *p & 63 : 0);
      }
      ++p;
      return v;
    };
    while (p < end) {
      number();
      number();
      const int target = number(), kept = number();
      open.emplace_back(target, (kept >> 1) + (kept & 1) + 1);
    }
  }
  while (!open.empty()) {
    auto [at, depth] = open.back();
    open.pop_back();
    while (at >= 0 && at < units(c) && c.depth[static_cast<std::size_t>(at)] < 0) {
      int arg = 0, here = at;
      std::uint8_t op = 0;
      for (;; ++here) {
        if (here >= units(c)) return;
        c.depth[static_cast<std::size_t>(here)] = depth;
        op = c.bytes[static_cast<std::size_t>(2 * here)];
        arg = arg << 8 | c.bytes[static_cast<std::size_t>(2 * here + 1)];
        if (g_ops[op] != extended) break;
      }
      const int next = here + 1 + g_caches[op];
      const int without = PyCompile_OpcodeStackEffectWithJump(op, arg, 0), with = PyCompile_OpcodeStackEffectWithJump(op, arg, 1);
      const int way = g_jump[op];
      if (way == 1 || way == 2) open.emplace_back(next + arg, depth + with);
      if (way == -1 || way == -2) open.emplace_back(next - arg, depth + with);
      if (way == 2 || way == -2 || way == 3 || without == PY_INVALID_STACK_EFFECT) break;
      depth += without;
      at = next;
    }
  }
}

Code* read(PyObject* object) {
  auto& all = codes();
  if (const auto found = all.find(object); found != all.end()) return found->second.get();
  if (all.size() >= 4096) return nullptr;
  auto* code = reinterpret_cast<PyCodeObject*>(object);
  PyObject* bytes = PyCode_GetCode(code);
  if (!bytes) {
    PyErr_Clear();
    return nullptr;
  }
  auto c = std::make_unique<Code>();
  const auto* p = reinterpret_cast<const std::uint8_t*>(PyBytes_AS_STRING(bytes));
  c->bytes.assign(p, p + PyBytes_GET_SIZE(bytes));
  Py_DECREF(bytes);
  find_depths(code, *c);
  c->line.resize(static_cast<std::size_t>(units(*c)));
  for (int i = 0; i < units(*c); ++i) c->line[static_cast<std::size_t>(i)] = PyCode_Addr2Line(code, 2 * i);
  Py_INCREF(object);  // its address is the key
  return (all[object] = std::move(c)).get();
}

// `+` and the like in the order of the interpreter's own table; not `@`.
constexpr int kInPlace = 13;  // from here on `+=` and the like
constexpr int kTruth = 16;    // a comparison that `if` asks for as one truth value
bool calculates(int arg) { return arg != 4 && arg != 17; }

bool reduces(PyObject* name) {
  for (const char* known : {"sum", "mean", "max", "min", "any", "all"})
    if (PyUnicode_CompareWithASCIIString(name, known) == 0) return true;
  return false;
}

// Follows the instructions from `at` to the one that takes the result.
Plan look(PyCodeObject* code, const Code& c, int at) {
  Plan plan;
  const Unit now = unit_at(c, at);
  plan.op = now.op;
  plan.depth = c.depth[static_cast<std::size_t>(at)];
  if (plan.depth < 0) return plan;
  int below = 0;  // places of the stack under the result
  switch (now.op) {
    case binary_op:
      if (!calculates(now.arg) || now.arg >= kInPlace) return plan;
      below = plan.depth - 2;
      break;
    case compare_op:
      if (now.arg & kTruth) return plan;
      below = plan.depth - 2;
      break;
    case unary_negative:
    case unary_invert: below = plan.depth - 1; break;
    case call:
      plan.count = now.arg;
      below = plan.depth - now.arg - 2;
      break;
    default: return plan;
  }
  std::vector<Thing> stack{{Thing::result, 0, {}}};
  const auto pop = [&] {
    if (stack.empty()) return Thing{Thing::stack, --below, {}};
    Thing t = std::move(stack.back());
    stack.pop_back();
    return t;
  };
  const auto need = [&](Thing& t, Must must, int inputs = 0) {
    if (t.from == Thing::result || t.from == Thing::method) return false;
    if (t.from == Thing::null) return must == Must::null;
    if (t.from == Thing::value) return must == Must::value || must == Must::array || must == Must::index;
    if (t.from == Thing::index) return must == Must::index;
    plan.needs.push_back({t, must, inputs});
    return true;
  };
  const auto name_of = [&](int k) { return PyTuple_GET_ITEM(code->co_names, k); };
  const int line = c.line[static_cast<std::size_t>(at)];
  at = now.next;
  for (int steps = 0; steps < 64 && at < units(c); ++steps) {
    const Unit u = unit_at(c, at);
    // A warning names the line it comes from.
    const bool here = c.line[static_cast<std::size_t>(u.next - 1)] == line || u.op != other;
    if (!here) return plan;
    switch (u.op) {
      case nop: break;
      case load_fast: stack.push_back({Thing::local, u.arg, {}}); break;
      case load_fast_two:
        stack.push_back({Thing::local, u.arg >> 4, {}});
        stack.push_back({Thing::local, u.arg & 15, {}});
        break;
      case load_deref: stack.push_back({Thing::cell, u.arg, {}}); break;
      case load_name: stack.push_back({Thing::name, u.arg, {}}); break;
      case load_global:
        stack.push_back({Thing::global, u.arg >> 1, {}});
        if (u.arg & 1) stack.push_back({Thing::null, 0, {}});
        break;
      case load_const: {
        PyObject* v = PyTuple_GET_ITEM(code->co_consts, u.arg);
        const bool number = PyLong_CheckExact(v) || PyFloat_CheckExact(v) || PyComplex_CheckExact(v);
        const bool index = v == Py_None || v == Py_Ellipsis || PySlice_Check(v) || PyTuple_CheckExact(v) || PyBool_Check(v);
        if (!number && !index) return plan;
        stack.push_back({number ? Thing::value : Thing::index, 0, {}});
        break;
      }
      case push_null: stack.push_back({Thing::null, 0, {}}); break;
      case load_attr: {
        Thing t = pop();
        PyObject* name = name_of(u.arg >> 1);
        if (t.from == Thing::result) {
          if (!(u.arg & 1) || !reduces(name)) return plan;
          // A sum of the result: the arguments, then the call.
          int more = 0;
          Unit v = unit_at(c, u.next);
          for (; v.op == load_const; v = unit_at(c, v.next)) ++more;
          plan.possible = (v.op == call && more == v.arg) || (v.op == call_kw && more == v.arg + 1);
          return plan;
        }
        if ((u.arg & 1) && PyUnicode_CompareWithASCIIString(name, "astype") == 0) {
          if (!need(t, Must::array)) return plan;
          stack.push_back({Thing::method, 0, {}});
          stack.push_back({Thing::method, 0, {}});
          break;
        }
        if (t.from == Thing::value || t.from == Thing::index || t.from == Thing::null || t.from == Thing::method) return plan;
        t.path.push_back(name);
        stack.push_back(std::move(t));
        if (u.arg & 1) stack.push_back({Thing::null, 0, {}});  // of a module or an object's own values: never a method
        break;
      }
      case build_slice:
      case build_tuple:
        for (int i = 0; i < u.arg; ++i) {
          Thing t = pop();
          if (!need(t, Must::index)) return plan;
        }
        stack.push_back({Thing::index, 0, {}});
        break;
      case binary_slice: {
        Thing stop = pop(), start = pop(), base = pop();
        if (!need(stop, Must::index) || !need(start, Must::index) || !need(base, Must::array)) return plan;
        stack.push_back({Thing::value, 0, {}});
        break;
      }
      case binary_subscr: {
        Thing key = pop(), base = pop();
        if (!need(key, Must::index) || !need(base, Must::array)) return plan;
        stack.push_back({Thing::value, 0, {}});
        break;
      }
      case store_subscr:
      case store_slice: {  // a[...] = result
        for (int i = 0; i < (u.op == store_slice ? 2 : 1); ++i)
          if (Thing key = pop(); !need(key, Must::index)) return plan;
        if (Thing base = pop(); !need(base, Must::array) || pop().from != Thing::result) return plan;
        plan.possible = c.line[static_cast<std::size_t>(at)] == line;
        return plan;
      }
      case unary_negative:
      case unary_invert: {
        Thing t = pop();
        if (t.from == Thing::result) {
          plan.possible = c.line[static_cast<std::size_t>(at)] == line;
          return plan;
        }
        if (!need(t, Must::value)) return plan;
        stack.push_back({Thing::value, 0, {}});
        break;
      }
      case binary_op:
      case compare_op: {
        if (u.op == binary_op && !calculates(u.arg)) return plan;
        Thing right = pop(), left = pop();
        const bool taken = right.from == Thing::result || left.from == Thing::result;
        if (right.from == Thing::result && left.from == Thing::result) return plan;
        if (right.from != Thing::result && !need(right, Must::value)) return plan;
        if (left.from != Thing::result && !need(left, Must::value)) return plan;
        if (taken) {
          plan.possible = c.line[static_cast<std::size_t>(at)] == line;
          return plan;
        }
        if (u.op == binary_op ? u.arg >= kInPlace : (u.arg & kTruth) != 0) return plan;
        stack.push_back({Thing::value, 0, {}});
        break;
      }
      case call: {
        bool taken = false;
        if (u.arg == 1 && stack.size() >= 3 && stack[stack.size() - 2].from == Thing::method) {  // a.astype(type)
          Thing type = pop();
          if (type.from == Thing::value || !need(type, Must::type)) return plan;
          pop();
          pop();
          stack.push_back({Thing::value, 0, {}});
          break;
        }
        for (int i = 0; i < u.arg; ++i) {
          Thing t = pop();
          if (t.from == Thing::result) taken = true;
          else if (!need(t, Must::value)) return plan;
        }
        Thing self = pop(), f = pop();
        if (!need(self, Must::null) || !need(f, Must::ufunc, u.arg)) return plan;
        if (taken) {
          plan.possible = c.line[static_cast<std::size_t>(at)] == line;
          return plan;
        }
        stack.push_back({Thing::value, 0, {}});
        break;
      }
      default: return plan;
    }
    at = u.next;
  }
  return plan;
}

bool plain_type(PyArrayObject* a) {
  const int type = PyArray_TYPE(a);
  return type == NPY_BOOL || PyTypeNum_ISINTEGER(type) || type == NPY_FLOAT || type == NPY_DOUBLE || type == NPY_CFLOAT || type == NPY_CDOUBLE;
}

bool is_array(PyObject* o) { return PyArray_CheckExact(o) && plain_type(reinterpret_cast<PyArrayObject*>(o)); }

bool is_number(PyObject* o) {
  return PyLong_CheckExact(o) || PyFloat_CheckExact(o) || PyComplex_CheckExact(o) || PyBool_Check(o) || PyArray_IsScalar(o, Number) ||
         PyArray_IsScalar(o, Bool);
}

bool is_index(PyObject* o) {
  if (o == Py_None || o == Py_Ellipsis || is_number(o) || is_array(o)) return true;
  if (PySlice_Check(o)) {
    const auto* s = reinterpret_cast<PySliceObject*>(o);
    for (PyObject* part : {s->start, s->stop, s->step})
      if (part != Py_None && !PyLong_CheckExact(part) && !PyArray_IsScalar(part, Integer)) return false;
    return true;
  }
  if (PyTuple_CheckExact(o)) {
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(o); ++i)
      if (PyTuple_CheckExact(PyTuple_GET_ITEM(o, i)) || !is_index(PyTuple_GET_ITEM(o, i))) return false;
    return true;
  }
  return false;
}

// What a name stands for now, without running any code; nullptr if that may take some.
PyObject* value_of(const Thing& t, const Frame* f, const PyCodeObject* code) {
  PyObject* v = nullptr;
  switch (t.from) {
    case Thing::local: v = t.place < code->co_nlocalsplus ? f->slots[t.place] : nullptr; break;
    case Thing::cell: {
      PyObject* cell = t.place < code->co_nlocalsplus ? f->slots[t.place] : nullptr;
      v = cell && PyCell_Check(cell) ? PyCell_GET(cell) : nullptr;
      break;
    }
    case Thing::stack: v = t.place >= 0 ? f->slots[code->co_nlocalsplus + t.place] : nullptr; break;
    case Thing::name:
      if (!f->locals || !PyDict_CheckExact(f->locals)) return nullptr;
      v = PyDict_GetItemWithError(f->locals, PyTuple_GET_ITEM(code->co_names, t.place));
      [[fallthrough]];
    case Thing::global:
      if (!v && PyDict_CheckExact(f->globals)) v = PyDict_GetItemWithError(f->globals, PyTuple_GET_ITEM(code->co_names, t.place));
      break;
    default: break;
  }
  PyErr_Clear();
  for (std::size_t i = 0; v && i < t.path.size(); ++i) {
    PyObject* name = t.path[i];
    if (PyModule_CheckExact(v)) {
      v = PyDict_GetItemWithError(PyModule_GetDict(v), name);
    } else if (PyArray_CheckExact(v)) {
      // The transpose and the parts of plain arrays are plain arrays again.
      if (PyUnicode_CompareWithASCIIString(name, "T") != 0 && PyUnicode_CompareWithASCIIString(name, "real") != 0) return nullptr;
    } else if (Py_TYPE(v)->tp_getattro == PyObject_GenericGetAttr && !_PyType_Lookup(Py_TYPE(v), name)) {
      PyObject* got = nullptr;
      if (PyObject_GetOptionalAttr(v, name, &got) < 0) PyErr_Clear();
      if (!got || Py_REFCNT(got) < 2) {
        Py_XDECREF(got);
        return nullptr;
      }
      Py_DECREF(got);  // the object holds it as well
      v = got;
    } else {
      return nullptr;
    }
    PyErr_Clear();
  }
  return v;
}

bool holds(const Need& need, const Frame* f, const PyCodeObject* code) {
  if (need.must == Must::null) return need.thing.from == Thing::stack && need.thing.place >= 0 && !f->slots[code->co_nlocalsplus + need.thing.place];
  PyObject* v = value_of(need.thing, f, code);
  if (!v) return false;
  switch (need.must) {
    case Must::value: return is_array(v) || is_number(v);
    case Must::array: return is_array(v);
    case Must::index: return is_index(v);
    case Must::ufunc: {
      if (!is_taken(v)) return false;
      const auto* u = reinterpret_cast<PyUFuncObject*>(v);
      return u->nin == need.inputs && u->nout == 1 && !u->core_enabled;
    }
    case Must::type: {  // one that numpy knows without running any code
      if (!PyType_Check(v)) return false;
      auto* t = reinterpret_cast<PyTypeObject*>(v);
      return t == &PyFloat_Type || t == &PyLong_Type || t == &PyBool_Type || t == &PyComplex_Type ||
             (!(t->tp_flags & Py_TPFLAGS_HEAPTYPE) && PyType_IsSubtype(t, &PyGenericArrType_Type));
    }
    default: return false;
  }
}

struct Place {
  const Frame* frame = nullptr;
  const PyCodeObject* code = nullptr;
  const Plan* plan = nullptr;
  PyObject* const* stack = nullptr;
};

// The plan for the instruction that runs now, if there is one that can work.
bool find_place(Place& p);
bool all_hold(const Place& p) {
  for (const Need& need : p.plan->needs)
    if (!holds(need, p.frame, p.code)) return no(14);
  g_why = 0;
  return true;
}

}  // namespace

namespace {

bool find_place(Place& p) {
  if (!g_known) return no(1);
  auto* f = reinterpret_cast<Frame*>(PyThreadState_GetUnchecked()->current_frame);
  if (!f || f->owner > 1 || !f->code || !PyCode_Check(f->code)) return no(2);  // of a function or generator
  auto* code = reinterpret_cast<PyCodeObject*>(f->code);
  const auto at = f->at - reinterpret_cast<const std::uint16_t*>(code->co_code_adaptive);
  if (at < 0 || at >= Py_SIZE(code)) return no(3);
  Code* c = read(f->code);
  if (!c) return no(4);
  auto found = c->plans.find(static_cast<int>(at));
  if (found == c->plans.end()) found = c->plans.emplace(static_cast<int>(at), look(code, *c, static_cast<int>(at))).first;
  const Plan& plan = found->second;
  if (!plan.possible) return no(5);
  p = {f, code, &plan, f->slots + code->co_nlocalsplus};
  return true;
}

}  // namespace

bool is_operator() {
  const auto* f = reinterpret_cast<Frame*>(PyThreadState_GetUnchecked()->current_frame);
  if (!g_known || !f || f->owner > 1 || !f->code || !PyCode_Check(f->code)) return false;
  const auto at = f->at - reinterpret_cast<const std::uint16_t*>(reinterpret_cast<PyCodeObject*>(f->code)->co_code_adaptive);
  const Code* c = at >= 0 && at < Py_SIZE(f->code) ? read(f->code) : nullptr;
  return c && unit_at(*c, static_cast<int>(at)).op == binary_op;
}

bool is_method_passed_on(PyObject* method, PyObject* self, PyObject* const* args, Py_ssize_t count) {
  Place p;
  if (!find_place(p)) return false;
  const int d = p.plan->depth, n = static_cast<int>(count);
  if (p.plan->op != call || p.plan->count != n || d < n + 2 || d > p.code->co_stacksize) return no(15);
  if (args != p.stack + d - n || p.stack[d - n - 1] != self || p.stack[d - n - 2] != method) return no(16);
  return all_hold(p);
}

bool is_passed_on(PyObject* ufunc, PyObject* const* args, int nin, PyObject* out) {
  Place p;
  if (!find_place(p)) return false;
  const Plan& plan = *p.plan;
  const PyCodeObject* code = p.code;
  // The operands of this very instruction?
  PyObject* const* stack = p.stack;
  const int d = plan.depth;
  if (d > code->co_stacksize || d < 1 || (d < 2 && plan.op != unary_negative && plan.op != unary_invert)) return no(6);
  if (out && (out != args[0] || plan.op == call || plan.op == compare_op)) return no(7);
  switch (plan.op) {
    case binary_op:
      if (nin == 1) {  // a power that numpy has a name for
        if (args[0] != stack[d - 2] || !(PyLong_CheckExact(stack[d - 1]) || PyFloat_CheckExact(stack[d - 1]))) return no(8);
      } else if (nin != 2 || !((args[0] == stack[d - 2] && args[1] == stack[d - 1]) || (args[1] == stack[d - 2] && args[0] == stack[d - 1]))) {
        return no(9);
      }
      break;
    case compare_op:
      if (nin != 2 || !((args[0] == stack[d - 2] && args[1] == stack[d - 1]) || (args[1] == stack[d - 2] && args[0] == stack[d - 1]))) return no(10);
      break;
    case unary_negative:
    case unary_invert:
      if (nin != 1 || args[0] != stack[d - 1]) return no(11);
      break;
    case call:
      if (plan.count != nin || d < nin + 2 || args != stack + d - nin || stack[d - nin - 1] || stack[d - nin - 2] != ufunc) return no(12);
      break;
    default: return no(13);
  }
  return all_hold(p);
}

void set_instructions(PyObject* numbers, PyObject* caches) {
  static const std::pair<const char*, Op> kNames[] = {
      {"BINARY_OP", binary_op}, {"COMPARE_OP", compare_op}, {"UNARY_NEGATIVE", unary_negative}, {"UNARY_INVERT", unary_invert},
      {"CALL", call}, {"CALL_KW", call_kw}, {"LOAD_FAST", load_fast}, {"LOAD_FAST_LOAD_FAST", load_fast_two}, {"LOAD_CONST", load_const},
      {"LOAD_GLOBAL", load_global}, {"LOAD_NAME", load_name}, {"LOAD_DEREF", load_deref}, {"LOAD_ATTR", load_attr}, {"PUSH_NULL", push_null},
      {"BUILD_SLICE", build_slice}, {"BUILD_TUPLE", build_tuple}, {"BINARY_SUBSCR", binary_subscr}, {"BINARY_SLICE", binary_slice},
      {"STORE_SUBSCR", store_subscr}, {"STORE_SLICE", store_slice},
      {"NOP", nop}, {"EXTENDED_ARG", extended}};
  PyObject *key, *value;
  Py_ssize_t pos = 0;
  bool all = PyDict_GET_SIZE(numbers) > 0;
  g_known = false;
  while (PyDict_Next(caches, &pos, &key, &value)) {
    PyObject* number = PyDict_GetItemWithError(numbers, key);
    const long op = number ? PyLong_AsLong(number) : -1;
    if (op >= 0 && op < 256) g_caches[op] = static_cast<std::uint8_t>(PyLong_AsLong(value));
  }
  for (const auto& [name, op] : kNames) {
    PyObject* number = PyDict_GetItemString(numbers, name);
    const long at = number ? PyLong_AsLong(number) : -1;
    all = all && at >= 0 && at < 256;
    if (at >= 0 && at < 256) g_ops[at] = op;
  }
  pos = 0;
  while (PyDict_Next(numbers, &pos, &key, &value)) {
    const long op = PyLong_AsLong(value);
    const char* name = PyUnicode_AsUTF8(key);
    if (op < 0 || op >= 256 || !name) continue;
    const std::string n = name;
    const bool back = n.find("BACKWARD") != std::string::npos;
    if (n.rfind("JUMP_", 0) == 0) g_jump[op] = back ? -2 : 2;
    else if (n.rfind("POP_JUMP_", 0) == 0 || n == "FOR_ITER" || n == "SEND") g_jump[op] = 1;
    else if (n.rfind("RETURN_", 0) == 0 || n == "RAISE_VARARGS" || n == "RERAISE") g_jump[op] = n == "RETURN_GENERATOR" ? 0 : 3;
  }
  g_known = all && !PyErr_Occurred();
  PyErr_Clear();
}

#else

bool is_operator() { return false; }
bool is_passed_on(PyObject*, PyObject* const*, int, PyObject*) { return no(1); }
bool is_method_passed_on(PyObject*, PyObject*, PyObject* const*, Py_ssize_t) { return no(1); }
void set_instructions(PyObject*, PyObject*) {}

#endif

}  // namespace turbo
