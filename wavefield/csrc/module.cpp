#include "device/python.h"
#include "grid.h"
#include "rings.h"

/* wavefield._electrons: what electrons.py calls. */
namespace {

using namespace m00nny::device;

/* (x, y, z, own), each [nz][ny][nx], and maybe a sparse part after them: rows, starts, columns, values */
struct Matrix
{
    Array x, y, z, own;
    wavefield::Grid grid;
    std::unique_ptr<Array> rows, starts, columns, values;
    explicit Matrix(PyObject* t) : x(part(t, 0), "d", 3), y(part(t, 1), "d", 3), z(part(t, 2), "d", 3), own(part(t, 3), "d", 3)
    {
        const Py_ssize_t* s = own.view.shape;
        for (const Array* a : {&x, &y, &z})
            for (int i = 0; i < 3; i++)
                if (a->view.shape[i] != s[i]) throw std::invalid_argument("the faces and the diagonal are of one shape");
        if (s[2] < 2) throw std::invalid_argument("two cells or more along x");
        const auto at = [](const Array& a) { return static_cast<const double*>(a.view.buf); };
        grid.nx = static_cast<int>(s[2]);
        grid.ny = static_cast<int>(s[1]);
        grid.nz = static_cast<int>(s[0]);
        grid.x = at(x);
        grid.y = at(y);
        grid.z = at(z);
        grid.own = at(own);
        if (PyTuple_GET_SIZE(t) == 4) return;
        rows = std::make_unique<Array>(PyTuple_GET_ITEM(t, 4), "i", 1);
        starts = std::make_unique<Array>(PyTuple_GET_ITEM(t, 5), "i", 1);
        columns = std::make_unique<Array>(PyTuple_GET_ITEM(t, 6), "i", 1);
        values = std::make_unique<Array>(PyTuple_GET_ITEM(t, 7), "d", 1);
        const auto whole = [](const Array& a) { return static_cast<const int*>(a.view.buf); };
        const Py_ssize_t count = rows->view.shape[0], entries = values->view.shape[0];
        if (starts->view.shape[0] != count + 1 || columns->view.shape[0] != entries || whole(*starts)[0] != 0 || whole(*starts)[count] != entries)
            throw std::invalid_argument("the sparse part is rows [n], starts [n + 1], columns and values [starts[n]]");
        for (Py_ssize_t i = 0; i < count; i++)
            if (whole(*rows)[i] < 0 || whole(*rows)[i] >= grid.cells() || whole(*starts)[i + 1] < whole(*starts)[i]) throw std::invalid_argument("a row of the sparse part is outside");
        for (Py_ssize_t i = 0; i < entries; i++)
            if (whole(*columns)[i] < 0 || whole(*columns)[i] >= grid.cells()) throw std::invalid_argument("a column of the sparse part is outside");
        grid.extra = static_cast<int>(count);
        grid.rows = whole(*rows);
        grid.starts = whole(*starts);
        grid.columns = whole(*columns);
        grid.values = at(*values);
    }
    static PyObject* part(PyObject* t, int i)
    {
        if (!PyTuple_Check(t) || (PyTuple_GET_SIZE(t) != 4 && PyTuple_GET_SIZE(t) != 8)) throw std::invalid_argument("a matrix is (x, y, z, own), and maybe (rows, starts, columns, values)");
        return PyTuple_GET_ITEM(t, i);
    }
};

double* written(const Array& a, Py_ssize_t cells)
{
    if (a.view.readonly) throw std::invalid_argument("the array is written to, and this one is read-only");
    if (a.view.shape[a.view.ndim - 1] != cells) throw std::invalid_argument("a vector has a number for each cell");
    return static_cast<double*>(a.view.buf);
}

PyObject* filter(PyObject*, PyObject* args)
{
    return guarded([&]() -> PyObject*
    {
        PyObject *matrix, *block;
        int degree, single, threads;
        double bottom, cut, top;
        if (!PyArg_ParseTuple(args, "OOidddpi", &matrix, &block, &degree, &bottom, &cut, &top, &single, &threads)) throw PythonError();
        const Matrix m(matrix);
        const Array u(block, "d", 2);
        double* const to = written(u, m.grid.cells());
        if (!(bottom < cut && cut < top) || degree < 1) throw std::invalid_argument("bottom < cut < top, and a degree of 1 or more");
        { const LibM00nnyNoGILScope without; wavefield::filter(m.grid, to, static_cast<int>(u.view.shape[0]), degree, bottom, cut, top, single, threads); }
        Py_RETURN_NONE;
    });
}

PyObject* apply(PyObject*, PyObject* args)
{
    return guarded([&]() -> PyObject*
    {
        PyObject *matrix, *block, *out;
        int threads;
        if (!PyArg_ParseTuple(args, "OOOi", &matrix, &block, &out, &threads)) throw PythonError();
        const Matrix m(matrix);
        const Array u(block, "d", 2), o(out, "d", 2);
        double* const to = written(o, m.grid.cells());
        if (u.view.shape[0] != o.view.shape[0] || u.view.shape[1] != o.view.shape[1]) throw std::invalid_argument("what goes in and what comes out are of one shape");
        { const LibM00nnyNoGILScope without; wavefield::apply(m.grid, static_cast<const double*>(u.view.buf), static_cast<int>(u.view.shape[0]), to, threads); }
        Py_RETURN_NONE;
    });
}

PyObject* solve(PyObject*, PyObject* args)
{
    return guarded([&]() -> PyObject*
    {
        PyObject *matrix, *right, *x;
        double tolerance;
        int most, floating, threads;
        if (!PyArg_ParseTuple(args, "OOOdipi", &matrix, &right, &x, &tolerance, &most, &floating, &threads)) throw PythonError();
        const Matrix m(matrix);
        const Array b(right, "d", 1), to(x, "d", 1);
        double* const place = written(to, m.grid.cells());
        if (b.view.shape[0] != m.grid.cells()) throw std::invalid_argument("a vector has a number for each cell");
        wavefield::Solved s;
        { const LibM00nnyNoGILScope without; s = wavefield::solve(m.grid, static_cast<const double*>(b.view.buf), place, tolerance, most, floating, threads); }
        return Py_BuildValue("id", s.turns, s.left);
    });
}

PyObject* depth(PyObject*, PyObject* args)
{
    return guarded([&]() -> PyObject*
    {
        PyObject *xs, *ys, *points, *starts, *to;
        int even, threads;
        if (!PyArg_ParseTuple(args, "OOOOpOi", &xs, &ys, &points, &starts, &even, &to, &threads)) throw PythonError();
        const Array x(xs, "d", 1), y(ys, "d", 1), p(points, "d", 2), s(starts, "i", 1), o(to, "d", 1);
        const Py_ssize_t count = x.view.shape[0];
        double* const out = written(o, count);
        if (y.view.shape[0] != count || p.view.shape[1] != 2) throw std::invalid_argument("x, y and what comes out are of one length, and a corner is x, y");
        const int* first = static_cast<const int*>(s.view.buf);
        for (Py_ssize_t i = 0; i < s.view.shape[0]; i++)
            if (first[i] < (i ? first[i - 1] : 0) || first[i] > p.view.shape[0]) throw std::invalid_argument("the outlines begin one after another");
        {
            const LibM00nnyNoGILScope without;
            wavefield::depth(static_cast<const double*>(x.view.buf), static_cast<const double*>(y.view.buf), count, static_cast<const double*>(p.view.buf),
                             static_cast<int>(p.view.shape[0]), first, static_cast<int>(s.view.shape[0]), even, out, threads);
        }
        Py_RETURN_NONE;
    });
}

/* (order, r, z, weight) of the nodes of a surface that goes round */
struct Round
{
    Array r, z, weight;
    wavefield::Surface surface;
    int turns = 0;
    static PyObject* part(PyObject* t, int i)
    {
        if (!PyTuple_Check(t) || PyTuple_GET_SIZE(t) != 4) throw std::invalid_argument("a surface is (order, r, z, weight)");
        return PyTuple_GET_ITEM(t, i);
    }
    Round(PyObject* t, int m) : r(part(t, 1), "d", 1), z(part(t, 2), "d", 1), weight(part(t, 3), "d", 1), turns(m)
    {
        const long order = PyLong_AsLong(part(t, 0));
        if (order == -1 && PyErr_Occurred()) throw PythonError();
        const Py_ssize_t count = r.view.shape[0];
        if (order < 1 || order > wavefield::MOST_NODES || count % order || z.view.shape[0] != count || weight.view.shape[0] != count) throw std::invalid_argument("r, z and weight have a number for each node, and a panel has 1 .. 24 of them");
        if (m < 0 || m > wavefield::MOST_TURNS) throw std::invalid_argument("0 to 12 turns");
        surface = {static_cast<int>(count / order), static_cast<int>(order), numbers(r), numbers(z), numbers(weight)};
    }
    static const double* numbers(const Array& a) { return static_cast<const double*>(a.view.buf); }
};

template <typename T>
T* filled(const Array& a, Py_ssize_t numbers)
{
    if (a.view.readonly || a.view.len != numbers * static_cast<Py_ssize_t>(sizeof(T))) throw std::invalid_argument("the array that is written to has another size, or is read-only");
    return static_cast<T*>(a.view.buf);
}

PyObject* normal_field(PyObject*, PyObject* args)
{
    return guarded([&]() -> PyObject*
    {
        PyObject *surface, *at, *out;
        int turns, threads;
        if (!PyArg_ParseTuple(args, "OiOOi", &surface, &turns, &at, &out, &threads)) throw PythonError();
        const Round s(surface, turns);
        const Array a(at, "d", 2), o(out, "d", 3);
        if (a.view.shape[0] != 4) throw std::invalid_argument("the targets are r, z and the normal's r, z");
        const Py_ssize_t count = a.view.shape[1];
        double* const to = filled<double>(o, (turns + 1) * count * s.surface.nodes());
        const double* const from = Round::numbers(a);
        { const LibM00nnyNoGILScope without; wavefield::normal_field(s.surface, turns, count, from, from + count, from + 2 * count, from + 3 * count, to, threads); }
        Py_RETURN_NONE;
    });
}

PyObject* normal_far(PyObject*, PyObject* args)
{
    return guarded([&]() -> PyObject*
    {
        PyObject *surface, *places, *normals, *out;
        int turns, threads;
        if (!PyArg_ParseTuple(args, "OiOOOi", &surface, &turns, &places, &normals, &out, &threads)) throw PythonError();
        const Round s(surface, turns);
        const Array p(places, "d", 2), n(normals, "d", 2), o(out, "Zd", 3);
        if (p.view.shape[1] != 3 || n.view.len != p.view.len) throw std::invalid_argument("places and normals are rows of x, y, z");
        auto* const to = filled<wavefield::Complex>(o, p.view.shape[0] * s.surface.nodes() * (2 * turns + 1));
        { const LibM00nnyNoGILScope without; wavefield::normal_far(s.surface, turns, p.view.shape[0], Round::numbers(p), Round::numbers(n), to, threads); }
        Py_RETURN_NONE;
    });
}

PyObject* field(PyObject*, PyObject* args)
{
    return guarded([&]() -> PyObject*
    {
        PyObject *surface, *density, *places, *out;
        int turns, threads;
        if (!PyArg_ParseTuple(args, "OiOOOi", &surface, &turns, &density, &places, &out, &threads)) throw PythonError();
        const Round s(surface, turns);
        const Array d(density, "Zd", 2), p(places, "d", 2), o(out, "Zd", 2);
        if (p.view.shape[1] != 3 || d.view.shape[0] != s.surface.nodes() || d.view.shape[1] != 2 * turns + 1) throw std::invalid_argument("a density is [nodes][2 turns + 1], and places are rows of x, y, z");
        auto* const to = filled<wavefield::Complex>(o, p.view.shape[0] * 4);
        { const LibM00nnyNoGILScope without; wavefield::field(s.surface, turns, static_cast<const wavefield::Complex*>(d.view.buf), p.view.shape[0], Round::numbers(p), to, threads); }
        Py_RETURN_NONE;
    });
}

PyMethodDef methods[] =
{
    {"normal_field", normal_field, METH_VARARGS, "(surface, turns, targets [4][n], out [turns + 1][n][nodes], threads): the field along the normal of a density 1 at each node; surface: (order, r, z, weight)."},
    {"normal_far",   normal_far,   METH_VARARGS, "(surface, turns, places [n][3], normals [n][3], out [n][nodes][2 turns + 1], threads): the same at places far from it."},
    {"field",        field,        METH_VARARGS, "(surface, turns, density [nodes][2 turns + 1], places [n][3], out [n][4], threads): adds the potential and the field."},
    {"filter", filter, METH_VARARGS, "(matrix, block, degree, bottom, cut, top, single, threads): leaves of each row what lies below cut."},
    {"apply",  apply,  METH_VARARGS, "(matrix, block, out, threads): the matrix times each row."},
    {"solve",  solve,  METH_VARARGS, "(matrix, right, x, tolerance, most, floating, threads) -> (turns, what is left)"},
    {"depth",  depth,  METH_VARARGS, "(x, y, points, starts, even, out, threads): how deep in the outlines each place is, below 0 outside."},
    {NULL, NULL, 0, NULL} /* sentinel */
};

PyModuleDef Electrons_Module =
{
    .m_base    = PyModuleDef_HEAD_INIT,
    .m_name    = "_electrons",
    .m_doc     = "The matrix of electrons and of their field on the cells of a box, and the charge on surfaces that go round",
    .m_size    = -1,
    .m_methods = methods,
};

} // namespace

PyMODINIT_FUNC
PyInit__electrons
(void)
{
    return LibM00nnyCreateModule(&Electrons_Module);
}
