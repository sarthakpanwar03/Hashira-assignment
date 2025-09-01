// hashira.cpp
// Build: g++ -O2 -std=c++17 hashira.cpp -o solve
// Run:   ./solve
// Requires: json.hpp (nlohmann single-header) in the same folder.

#include <iostream>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <vector>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <algorithm>
#include <string>

#include "json.hpp" // nlohmann::json single-header
using json = nlohmann::json;

// -------- Base-N parser (2..16) -> long double --------
long double parseInBaseToLongDouble(const std::string &s, int base)
{
    auto valOf = [](char c) -> int
    {
        if ('0' <= c && c <= '9')
            return c - '0';
        if ('a' <= c && c <= 'f')
            return 10 + (c - 'a');
        if ('A' <= c && c <= 'F')
            return 10 + (c - 'A');
        return -1;
    };
    if (base < 2 || base > 16)
        throw std::runtime_error("Base out of range [2..16]");
    long double acc = 0.0L;
    for (char c : s)
    {
        if (c == '_' || c == ' ')
            continue;
        int v = valOf(c);
        if (v < 0 || v >= base)
        {
            throw std::runtime_error("Invalid digit '" + std::string(1, c) + "' for base " + std::to_string(base));
        }
        acc = acc * (long double)base + (long double)v;
    }
    return acc;
}

// -------- Solve linear system A x = b (n x n), Gaussian elim + partial pivoting --------
std::vector<long double> solveLinear(std::vector<std::vector<long double>> A,
                                     std::vector<long double> b)
{
    const int n = (int)A.size();
    if ((int)b.size() != n)
        throw std::runtime_error("Dimension mismatch");
    // Augment
    for (int i = 0; i < n; i++)
        A[i].push_back(b[i]);

    // Elimination
    for (int col = 0; col < n; ++col)
    {
        // Pivot
        int piv = col;
        for (int r = col + 1; r < n; ++r)
            if (fabsl(A[r][col]) > fabsl(A[piv][col]))
                piv = r;
        if (fabsl(A[piv][col]) < 1e-24L)
            throw std::runtime_error("Singular/ill-conditioned system (choose different points).");
        if (piv != col)
            std::swap(A[piv], A[col]);

        // Normalize pivot row
        long double div = A[col][col];
        for (int k = col; k <= n; ++k)
            A[col][k] /= div;

        // Eliminate below
        for (int r = col + 1; r < n; ++r)
        {
            long double factor = A[r][col];
            for (int k = col; k <= n; ++k)
                A[r][k] -= factor * A[col][k];
        }
    }

    // Back-substitution
    std::vector<long double> x(n);
    for (int r = n - 1; r >= 0; --r)
    {
        long double sum = A[r][n];
        for (int c = r + 1; c < n; ++c)
            sum -= A[r][c] * x[c];
        x[r] = sum / A[r][r]; // A[r][r] should be 1
    }
    return x;
}

// -------- Build Vandermonde system for degree m using first k points --------
struct FitResult
{
    int degree{};
    std::vector<long double> coef; // size m+1, where f(x) = c[m] x^m + ... + c[1] x + c[0]
    long double max_abs_err{};
    bool quadratic{};
    long double D{};
    long double r1{}, r2{};
    long double c_via_roots{};
};

FitResult fitPolynomial_fromJSON(const std::string &json_text)
{
    json J = json::parse(json_text);

    // Read k (degree m = k-1); fall back to 3 if absent
    int k = 3;
    if (J.contains("keys") && J["keys"].contains("k"))
        k = J["keys"]["k"].get<int>();
    int m = k - 1;

    // Collect points (x from outer key; y decoded by base)
    std::vector<std::pair<long double, long double>> pts;
    for (auto it = J.begin(); it != J.end(); ++it)
    {
        if (it.key() == "keys")
            continue;
        int x;
        try
        {
            x = std::stoi(it.key());
        }
        catch (...)
        {
            continue;
        }
        const json &obj = it.value();
        if (!obj.contains("base") || !obj.contains("value"))
            continue;
        int base = obj["base"].is_string() ? std::stoi(obj["base"].get<std::string>())
                                           : obj["base"].get<int>();
        std::string valStr = obj["value"].get<std::string>();
        long double y = parseInBaseToLongDouble(valStr, base);
        pts.emplace_back((long double)x, y);
    }
    if ((int)pts.size() < k)
        throw std::runtime_error("Not enough points for requested k.");

    // Sort by x and take first k points
    std::sort(pts.begin(), pts.end(),
              [](auto &a, auto &b)
              { return a.first < b.first; });
    std::vector<std::pair<long double, long double>> use(pts.begin(), pts.begin() + k);

    // Build Vandermonde A (k x k) and RHS b (k)
    // coef layout: c[0] + c[1] x + ... + c[m] x^m
    std::vector<std::vector<long double>> A(k, std::vector<long double>(k, 0.0L));
    std::vector<long double> b(k, 0.0L);
    for (int i = 0; i < k; ++i)
    {
        long double x = use[i].first;
        long double powx = 1.0L;
        for (int j = 0; j < k; ++j)
        {
            A[i][j] = powx; // j-th column is x^j
            powx *= x;
        }
        b[i] = use[i].second;
    }

    // Solve for coefficients in ascending order (c[0]..c[m])
    std::vector<long double> c = solveLinear(A, b);

    // Compute max error on any extra points
    long double max_err = 0.0L;
    for (size_t i = k; i < pts.size(); ++i)
    {
        long double x = pts[i].first, y = pts[i].second;
        // Horner evaluation
        long double fx = 0.0L;
        for (int j = m; j >= 0; --j)
            fx = fx * x + c[j];
        max_err = std::max(max_err, fabsl(fx - y));
    }

    FitResult R;
    R.degree = m;
    R.coef = c; // ascending order
    R.max_abs_err = max_err;
    R.quadratic = (m == 2);

    if (R.quadratic)
    {
        // For ax^2 + bx + c_const we stored c as ascending:
        // c[0] = c_const, c[1] = b, c[2] = a
        long double a = c[2], b1 = c[1], c0 = c[0];
        R.D = b1 * b1 - 4.0L * a * c0;
        if (R.D >= 0.0L)
        {
            long double sqrtD = std::sqrt((long double)R.D);
            R.r1 = (-b1 + sqrtD) / (2.0L * a);
            R.r2 = (-b1 - sqrtD) / (2.0L * a);
            R.c_via_roots = a * R.r1 * R.r2; // should == c0
        }
        else
        {
            R.r1 = R.r2 = std::numeric_limits<long double>::quiet_NaN();
            R.c_via_roots = std::numeric_limits<long double>::quiet_NaN();
        }
    }
    return R;
}

static void solve_one_file(const std::string &path)
{
    std::ifstream fin(path);
    if (!fin)
    {
        std::cerr << "Error: cannot open '" << path << "'.\n";
        return;
    }
    std::ostringstream ss;
    ss << fin.rdbuf();
    try
    {
        FitResult R = fitPolynomial_fromJSON(ss.str());

        std::cout << "=== " << path << " ===\n";
        std::cout.setf(std::ios::fixed);
        std::cout << std::setprecision(12);

        // Print coefficients in descending powers: a_m ... a_0
        // Our storage is ascending (c[0]..c[m]) so print reversed.
        std::cout << "Degree (m) = " << R.degree << "  (k = " << (R.degree + 1) << ")\n";
        std::cout << "Coefficients (descending powers):\n";
        for (int j = R.degree; j >= 0; --j)
        {
            std::cout << "  coeff x^" << j << " = " << R.coef[j] << "\n";
        }

        if (R.quadratic)
        {
            long double a = R.coef[2], b = R.coef[1], c = R.coef[0];
            std::cout << "\nQuadratic extras:\n";
            std::cout << "  a = " << a << ", b = " << b << ", c = " << c << "\n";
            std::cout << "  Discriminant D = " << R.D << "\n";
            if (std::isfinite(R.r1) && std::isfinite(R.r2))
            {
                std::cout << "  Roots: r1 = " << R.r1 << ", r2 = " << R.r2 << "\n";
                std::cout << "  c (via a*r1*r2) = " << R.c_via_roots << "\n";
            }
            else
            {
                std::cout << "  Roots are complex (D < 0)\n";
            }
        }

        if (R.max_abs_err > 0.0L)
        {
            std::cout << "Max |f(x)-y| over extra points = " << R.max_abs_err << "\n";
        }
        std::cout << "\n";
    }
    catch (const std::exception &e)
    {
        std::cerr << "Failed on '" << path << "': " << e.what() << "\n\n";
    }
}

int main()
{
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    // Reads these two testcases automatically:
    solve_one_file("file1.json");
    solve_one_file("file2.json");
    return 0;
}