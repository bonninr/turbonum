// Methods of built-in types that ours stand in for.
#pragma once

#include <pybind11/pybind11.h>

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace turbo {

namespace py = pybind11;

#if PY_VERSION_HEX < 0x030D0000
using PyCFunctionFastWithKeywords = _PyCFunctionFastWithKeywords;  // its name before 3.13
#endif

// A method of a type that ours stands in for.
struct Method {
  const char* name;
  PyCFunctionFastWithKeywords ours;
  PyObject* original = nullptr;
  PyObject* descriptor = nullptr;
  PyMethodDef def{};
  bool taken = false;

  void take(PyTypeObject* type) {
    if (taken) return;
    PyObject* now = PyDict_GetItemString(type->tp_dict, name);
    if (!now) throw std::runtime_error(std::string("turbonum: no method ") + name);
    if (!descriptor) {
      PyObject* doc = PyObject_GetAttrString(now, "__doc__");  // stays: the text is read from it
      const char* text = doc && PyUnicode_Check(doc) ? PyUnicode_AsUTF8(doc) : nullptr;
      PyErr_Clear();
      def = {name, reinterpret_cast<PyCFunction>(reinterpret_cast<void (*)()>(ours)), METH_FASTCALL | METH_KEYWORDS, text};
      descriptor = PyDescr_NewMethod(type, &def);
      if (!descriptor) throw py::error_already_set();
    }
    Py_INCREF(now);
    Py_XDECREF(std::exchange(original, now));
    put(type, descriptor);
    taken = true;
  }
  void give_back(PyTypeObject* type) {
    if (!taken) return;
    put(type, original);
    taken = false;
  }
  void put(PyTypeObject* type, PyObject* value) const {
    if (PyDict_SetItemString(type->tp_dict, name, value) < 0) throw py::error_already_set();
    PyType_Modified(type);
  }
  PyObject* pass_on(PyObject* self, PyObject* const* args, Py_ssize_t count, PyObject* names) const {
    const Py_ssize_t all = count + (names ? PyTuple_GET_SIZE(names) : 0);
    PyObject* few[12];
    std::vector<PyObject*> many;
    PyObject** to = few;
    if (all + 1 > 12) {
      many.resize(static_cast<std::size_t>(all) + 1);
      to = many.data();
    }
    to[0] = self;
    std::copy(args, args + all, to + 1);
    return PyObject_Vectorcall(original, to, static_cast<std::size_t>(count) + 1, names);
  }
};

}  // namespace turbo
