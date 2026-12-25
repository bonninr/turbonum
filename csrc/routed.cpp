// The callable that stands in for a numpy function at Python level.
//
// Most calls in a program are for small arrays, where a wrapper written in
// Python costs more than there is to gain. This one passes small arrays on to
// numpy in a few nanoseconds, or sorts them itself, and hands large ones to
// the Python side.
#include "routed.h"

#define NO_IMPORT_ARRAY
#define PY_ARRAY_UNIQUE_SYMBOL turbonum_array
#include <numpy/arrayobject.h>

#include <cstddef>
#include <cstring>
#include <vector>
#include <structmember.h>

#include "keys.h"

namespace py = pybind11;

namespace turbo {
namespace {

struct Routed {
  PyObject_HEAD
  vectorcallfunc call;
  PyObject* small;  // numpy's function
  PyObject* large;  // a Python function that takes any arguments
  PyObject* dict;
  PyObject* weak;
  Py_ssize_t at;    // the argument whose size counts
  Py_ssize_t most;  // items of a small array
  int sorts;
  Quick quick;      // or nullptr
};

std::vector<QuickEntry>& quick_functions() {
  static auto* all = new std::vector<QuickEntry>;
  return *all;
}

Routed* self_of(PyObject* o) { return reinterpret_cast<Routed*>(o); }

template <class T>
void sort_into(PyArrayObject* a, PyArrayObject* out) {
  const auto* v = static_cast<const T*>(PyArray_DATA(a));
  auto* to = static_cast<T*>(PyArray_DATA(out));
  const npy_intp n = PyArray_SIZE(a);
  if (n < 2048) return sort_copy(v, n, to);
  Py_BEGIN_ALLOW_THREADS
  sort_copy(v, n, to);
  Py_END_ALLOW_THREADS
}

// np.sort(a) for one line of plain numbers; nullptr without an error for others.
PyObject* sorted(PyArrayObject* a) {
  if (PyArray_NDIM(a) != 1 || !PyArray_IS_C_CONTIGUOUS(a) || !PyArray_ISBEHAVED_RO(a)) return nullptr;
  PyArray_Descr* d = PyArray_DESCR(a);
  void (*sort)(PyArrayObject*, PyArrayObject*) = nullptr;
  const bool wide = PyDataType_ELSIZE(d) == 8;
  switch (d->type_num) {
    case NPY_DOUBLE: sort = sort_into<double>; break;
    case NPY_FLOAT: sort = sort_into<float>; break;
    case NPY_INT: case NPY_LONG: case NPY_LONGLONG: sort = wide ? sort_into<std::int64_t> : sort_into<std::int32_t>; break;
    case NPY_UINT: case NPY_ULONG: case NPY_ULONGLONG: sort = wide ? sort_into<u64> : sort_into<u32>; break;
    default: return nullptr;
  }
  Py_INCREF(d);
  PyObject* out = PyArray_NewFromDescr(&PyArray_Type, d, 1, PyArray_DIMS(a), nullptr, nullptr, 0, nullptr);
  if (out) sort(a, reinterpret_cast<PyArrayObject*>(out));
  return out;
}

PyObject* call(PyObject* self, PyObject* const* args, std::size_t flags, PyObject* names) {
  Routed* r = self_of(self);
  const Py_ssize_t count = PyVectorcall_NARGS(flags);
  if (r->quick) {
    PyObject* made = r->quick(args, count, names);
    if (made || PyErr_Occurred()) return made;
  }
  if (count > r->at && PyArray_CheckExact(args[r->at])) {
    auto* a = reinterpret_cast<PyArrayObject*>(args[r->at]);
    if (PyArray_SIZE(a) < r->most) {
      if (r->sorts && count == 1 && !names) {
        PyObject* out = sorted(a);
        if (out || PyErr_Occurred()) return out;
      }
      return PyObject_Vectorcall(r->small, args, flags, names);
    }
  }
  if (count > r->at && (PyList_CheckExact(args[r->at]) || PyTuple_CheckExact(args[r->at]))) {  // of arrays, all small
    PyObject* const* items = PySequence_Fast_ITEMS(args[r->at]);
    const Py_ssize_t n = PySequence_Fast_GET_SIZE(args[r->at]);
    npy_intp total = 0;
    Py_ssize_t i = 0;
    for (; i < n && PyArray_CheckExact(items[i]); ++i) total += PyArray_SIZE(reinterpret_cast<PyArrayObject*>(items[i]));
    if (n > 0 && i == n && total < r->most) return PyObject_Vectorcall(r->small, args, flags, names);
  }
  PyObject* made = PyObject_Vectorcall(r->large, args, flags & ~PY_VECTORCALL_ARGUMENTS_OFFSET, names);
  if (made != Py_NotImplemented) return made;
  Py_DECREF(made);
  return PyObject_Vectorcall(r->small, args, flags, names);
}

PyObject* make(PyTypeObject* type, PyObject* args, PyObject*) {
  PyObject *small, *large;
  Py_ssize_t at, most;
  int sorts;
  const char* name = "";
  if (!PyArg_ParseTuple(args, "OOnnp|s", &small, &large, &at, &most, &sorts, &name)) return nullptr;
  auto* r = reinterpret_cast<Routed*>(type->tp_alloc(type, 0));
  if (!r) return nullptr;
  r->call = call;
  r->small = Py_NewRef(small);
  r->large = Py_NewRef(large);
  r->at = at;
  r->most = most;
  r->sorts = sorts;
  r->quick = nullptr;
  for (const QuickEntry& e : quick_functions())
    if (std::strcmp(e.name, name) == 0) r->quick = e.function;
  return reinterpret_cast<PyObject*>(r);
}

int visit_all(PyObject* self, visitproc visit, void* arg) {
  Routed* r = self_of(self);
  Py_VISIT(Py_TYPE(self));
  Py_VISIT(r->small);
  Py_VISIT(r->large);
  Py_VISIT(r->dict);
  return 0;
}

int clear_all(PyObject* self) {
  Routed* r = self_of(self);
  Py_CLEAR(r->small);
  Py_CLEAR(r->large);
  Py_CLEAR(r->dict);
  return 0;
}

void drop(PyObject* self) {
  PyTypeObject* type = Py_TYPE(self);
  PyObject_GC_UnTrack(self);
  if (self_of(self)->weak) PyObject_ClearWeakRefs(self);
  clear_all(self);
  type->tp_free(self);
  Py_DECREF(type);
}

// As a function in a class body: bound to the instance.
PyObject* bind(PyObject* self, PyObject* instance, PyObject*) {
  return instance && instance != Py_None ? PyMethod_New(self, instance) : Py_NewRef(self);
}

PyObject* show(PyObject* self) { return PyObject_Repr(self_of(self)->small); }

// Pickled by name, as functions are.
PyObject* reduce(PyObject* self, PyObject*) { return PyObject_GetAttrString(self, "__qualname__"); }

PyMethodDef methods[] = {{"__reduce__", reduce, METH_NOARGS, nullptr}, {nullptr, nullptr, 0, nullptr}};

PyMemberDef members[] = {
    {"__vectorcalloffset__", T_PYSSIZET, offsetof(Routed, call), READONLY, nullptr},
    {"__dictoffset__", T_PYSSIZET, offsetof(Routed, dict), READONLY, nullptr},
    {"__weaklistoffset__", T_PYSSIZET, offsetof(Routed, weak), READONLY, nullptr},
    {nullptr, 0, 0, 0, nullptr},
};

PyGetSetDef attributes[] = {
    {"__dict__", PyObject_GenericGetDict, PyObject_GenericSetDict, nullptr, nullptr},
    {nullptr, nullptr, nullptr, nullptr, nullptr},
};

template <class F>
void* slot(F* f) {
  return reinterpret_cast<void*>(f);
}

}  // namespace

void add_quick(const QuickEntry* entries, std::size_t count) { quick_functions().insert(quick_functions().end(), entries, entries + count); }

void add_routed(py::module_& m) {
  PyType_Slot slots[] = {
      {Py_tp_new, slot(make)},          {Py_tp_dealloc, slot(drop)},     {Py_tp_traverse, slot(visit_all)},
      {Py_tp_clear, slot(clear_all)},   {Py_tp_call, slot(PyVectorcall_Call)}, {Py_tp_descr_get, slot(bind)},
      {Py_tp_repr, slot(show)},         {Py_tp_methods, methods},        {Py_tp_members, members},
      {Py_tp_getset, attributes},       {0, nullptr},
  };
  PyType_Spec spec{"turbonum._core.Routed", static_cast<int>(sizeof(Routed)), 0,
                   Py_TPFLAGS_DEFAULT | Py_TPFLAGS_HAVE_GC | Py_TPFLAGS_HAVE_VECTORCALL, slots};
  PyObject* type = PyType_FromSpec(&spec);
  if (!type) throw py::error_already_set();
  m.attr("Routed") = py::reinterpret_steal<py::object>(type);
}

}  // namespace turbo
