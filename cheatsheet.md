# Python Cheatsheet

**eWinter Arc — Day 1 | Kaggle Python course revision notes**

A beginner-friendly reference for the seven lessons in [Kaggle's 5-hour Python course](https://www.kaggle.com/learn/python), written in my own words with original examples focused on electronics, sensors and data science. Examples use Python 3.11 syntax.

## Contents

1. [Python basics](#1-python-basics)
2. [Functions and getting help](#2-functions-and-getting-help)
3. [Booleans and conditionals](#3-booleans-and-conditionals)
4. [Lists and tuples](#4-lists-and-tuples)
5. [Loops and list comprehensions](#5-loops-and-list-comprehensions)
6. [Strings and dictionaries](#6-strings-and-dictionaries)
7. [External libraries](#7-external-libraries)
8. [Practice mini-project: sensor anomaly detection](#8-practice-mini-project-sensor-anomaly-detection)
9. [Quick reference and debugging](#9-quick-reference-and-debugging)

---

## 1. Python basics

### Variables and data types

A variable is a name that refers to a value. Python determines the type from the value assigned to it.

```python
sensor_count = 5          # int: whole number
voltage = 3.3             # float: decimal number
sensor_name = "ESP32"     # str: text
is_connected = True       # bool: True or False
result = None            # no value yet

print(voltage)           # 3.3
print(type(voltage))     # <class 'float'>
```

- Variable names are case-sensitive: `Voltage` and `voltage` differ.
- Use meaningful names with underscores, such as `sensor_count`.
- A comment starts with `#`; Python ignores it.
- Indentation defines code blocks. Use four spaces consistently.

### Arithmetic

| Operator | Meaning | Example |
| --- | --- | --- |
| `+` | Addition | `7 + 2` → `9` |
| `-` | Subtraction | `7 - 2` → `5` |
| `*` | Multiplication | `7 * 2` → `14` |
| `/` | True division | `7 / 2` → `3.5` |
| `//` | Floor division | `7 // 2` → `3` |
| `%` | Remainder | `7 % 2` → `1` |
| `**` | Exponent | `7 ** 2` → `49` |

Python follows operator precedence. Use parentheses to make your intent clear.

```python
resistance = 220
voltage = 5
current = voltage / resistance
print(round(current, 4))  # 0.0227

count = 0
count += 1                # same as count = count + 1
```

### Useful built-in functions and type conversion

```python
print(min(3, 8, 1))      # 1
print(max(3, 8, 1))      # 8
print(abs(-12))          # 12
print(round(3.14159, 2)) # 3.14

print(int(3.9))          # 3 (truncates toward zero)
print(float("3.3"))      # 3.3
print(str(220))          # "220"
```

**Remember:** `=` assigns a value; `==` compares two values. `**` means exponentiation, not `^` (bitwise XOR).

---

## 2. Functions and getting help

A function is reusable code that carries out a task. Define it with `def`, then call it using parentheses.

```python
def calculate_current(voltage, resistance):
    """Return current in amperes."""
    return voltage / resistance

current = calculate_current(5, 220)
print(round(current, 4))  # 0.0227
```

- **Parameter:** a name listed in the function definition, e.g. `voltage`.
- **Argument:** a value supplied when calling a function, e.g. `5`.
- **Return:** sends the result back to the caller.
- **Docstring:** a string immediately after the function header describing what it does.
- Variables created inside a function are normally local to that function.

### Default values and keyword arguments

```python
def exceeds_limit(reading, threshold=0.5):
    return reading > threshold

print(exceeds_limit(0.98))                    # True
print(exceeds_limit(0.98, threshold=1.0))    # False
```

A function can take another function as an argument:

```python
values = [0.12, -0.98, 0.35]
print(max(values, key=abs))  # -0.98, largest absolute value
```

### Getting help

```python
help(round)
help(str.split)
```

Use `help()` to inspect what a function does and what arguments it accepts. VS Code also offers suggestions and documentation while typing.

### Print vs return

`print()` displays something. `return` makes a result available to the code that called the function.

```python
def double(x):
    return x * 2

answer = double(4)
print(answer + 1)  # 9
```

A function without an executed `return` statement returns `None`.

**Remember:** Call `double(4)` rather than just referring to `double` if you want to execute it.

---

## 3. Booleans and conditionals

A Boolean is either `True` or `False`. Comparison operators produce Boolean answers.

| Operator | Meaning |
| --- | --- |
| `==` | Equal to |
| `!=` | Not equal to |
| `>` / `<` | Greater than / less than |
| `>=` / `<=` | Greater or less than, including equality |

### Logical operators

| Operator | Meaning |
| --- | --- |
| `and` | Both conditions must be true |
| `or` | At least one condition must be true |
| `not` | Reverses a Boolean condition |

```python
voltage = 3.3
connected = True

print(voltage > 3 and connected)  # True
print(0 <= voltage <= 5)         # True
print(not connected)             # False
```

Precedence: `not` before `and`, then `or`. Use parentheses when mixing them. Logical operators short-circuit: Python skips evaluating the right side if the first side already determines the result.

### if, elif, else

```python
reading = 0.98

if reading > 0.8:
    print("Critical")
elif reading > 0.5:
    print("Warning")
else:
    print("Normal")
```

Conditions are checked from top to bottom. Only the first true branch in an `if/elif/else` chain runs. Separate `if` statements are independent and can both run.

### Truthiness and membership

Empty strings, empty lists, zero, `None` and `False` are false in conditions. Most other values are true.

```python
readings = []
if not readings:
    print("No data available")

print("error" in "sensor error")  # True
print(bool("False"))              # True: non-empty string
```

**Remember:** Don't write `if x == 1 or 2:`. Write `if x == 1 or x == 2:` or `if x in (1, 2):`.

---

## 4. Lists and tuples

A list is an ordered, changeable collection. It can store multiple values.

```python
readings = [0.12, 0.15, 0.11, 0.98, 0.13]

print(readings[0])    # 0.12: Python starts at index 0
print(readings[-1])   # 0.13: last element
print(readings[1:4])  # [0.15, 0.11, 0.98]
print(readings[:2])   # [0.12, 0.15]
print(readings[2:])   # [0.11, 0.98, 0.13]
print(readings[::-1]) # reversed copy
```

Slicing uses `list[start:stop:step]`. The start is included; the stop is excluded.

### Modifying lists

```python
values = [10, 20, 30]
values[1] = 25        # [10, 25, 30]
values.append(40)    # [10, 25, 30, 40]
values.extend([50, 60])
values.insert(0, 5)
values.remove(25)    # removes first matching value
last = values.pop()  # removes and returns the final value (60)
```

| Operation | Purpose |
| --- | --- |
| `len(values)` | Number of items |
| `sum(values)` | Total of numeric items |
| `min(values)` | Smallest item |
| `max(values)` | Largest item |
| `value in values` | Check membership |
| `values.index(value)` | Find first matching index |
| `values.count(value)` | Count occurrences |

### Sorting and copying

```python
values = [8, 2, 5]
ordered = sorted(values)   # returns a new sorted list
print(values)              # [8, 2, 5] (unchanged)
values.sort()              # changes values in place

original = [1, 2, 3]
copy = original.copy()
copy.append(4)
print(original)            # [1, 2, 3]
```

`copy = original` would refer to the same list, not an independent list. `copy()` creates a shallow copy; nested lists may still be shared.

### Nested lists

```python
data = [[1, 2], [3, 4]]
print(data[1][0])  # 3
```

### Tuples

A tuple is ordered but cannot have its element positions reassigned.

```python
coordinates = (10, 20)
x, y = coordinates  # tuple unpacking
print(x, y)         # 10 20

single = (5,)       # one-item tuple needs a comma
```

Use a tuple for fixed collections, such as coordinates or a pair of returned values.

**Remember:** List indices start at zero. Accessing an index outside the list raises `IndexError`. Also, `append()` and `sort()` modify a list and return `None`.

---

## 5. Loops and list comprehensions

### for loops

A `for` loop repeats a block for every item in an iterable such as a list, string or range.

```python
readings = [0.12, 0.15, 0.98]

for reading in readings:
    print(reading)
```

```python
for i in range(5):
    print(i)  # 0, 1, 2, 3, 4 on separate lines

for i in range(2, 10, 2):
    print(i)  # 2, 4, 6, 8
```

`range(start, stop, step)` excludes the stop value.

### while loops

A `while` loop repeats as long as its condition remains true.

```python
count = 0

while count < 3:
    print(count)
    count += 1
```

Update the condition as needed so the loop eventually ends.

### break and continue

```python
for reading in [0.1, 0.9, 0.3]:
    if reading > 0.5:
        print("First anomaly:", reading)
        break  # exit the loop
```

```python
for reading in [-1, 0.3, 0.6]:
    if reading < 0:
        continue  # skip invalid reading
    print(reading)
```

### Counting and accumulation

```python
readings = [0.12, 0.15, 0.11, 0.98, 0.13]
count = 0

for r in readings:
    if r > 0.5:
        count += 1

print(count)  # 1
```

### List comprehensions

Compact syntax for creating a new list.

```python
values = [1, 2, 3, 4]

squares = [x ** 2 for x in values]
print(squares)  # [1, 4, 9, 16]

even_squares = [x ** 2 for x in values if x % 2 == 0]
print(even_squares)  # [4, 16]
```

General pattern: `[expression for item in iterable if condition]`. The filter is optional.

```python
readings = [0.12, 0.98, 0.13]
anomalies = [r for r in readings if r > 0.5]
print(anomalies)  # [0.98]
```

### Helpful loop tools

```python
for i, value in enumerate([0.1, 0.2]):
    print(i, value)

for sensor, value in zip(["A", "B"], [0.1, 0.2]):
    print(sensor, value)
```

`enumerate()` provides indices and values together. `zip()` pairs items from iterables and stops at the shortest one.

**Remember:** Prefer a regular loop if a comprehension becomes difficult to read, and don't modify a list while iterating over it unless you know the consequences.

---

## 6. Strings and dictionaries

### Strings

A string is text, enclosed in single or double quotes. Strings are immutable.

```python
name = "ESP32"
print(name[0])      # E
print(name[-1])     # 2
print(name[:3])     # ESP
print(len(name))    # 5
print("ESP" in name)  # True
```

### Common string methods

```python
text = "  Sensor Error  "

print(text.strip())      # Sensor Error
print(text.lower())      #   sensor error
print(text.upper())      #   SENSOR ERROR
print(text.replace("Error", "Ready"))
print("A,B,C".split(","))  # ['A', 'B', 'C']
print("-".join(["A", "B", "C"]))  # A-B-C
print("sensor.csv".endswith(".csv"))  # True
```

Methods like `strip()` and `replace()` return new strings, rather than modifying the original.

### Formatting strings

Use f-strings to insert variables and control numeric formatting.

```python
sensor = "A"
voltage = 3.33333
print(f"Sensor {sensor}: {voltage:.2f} V")
# Sensor A: 3.33 V

print("Sensor {} is ready".format(sensor))
```

Escape sequences include `\n` for a newline, `\t` for a tab and `\\` for a literal backslash. Raw strings are useful for Windows paths: `r"C:\Users\HP\Desktop"`.

### Dictionaries

A dictionary stores key-value pairs. Keys must be unique and hashable (strings and numbers are common choices).

```python
sensor = {
    "name": "A",
    "reading": 0.98,
    "connected": True
}

print(sensor["reading"])       # 0.98
sensor["reading"] = 0.15        # update a key
sensor["unit"] = "V"            # add a key
print(sensor.get("battery", 0)) # default if key is missing
print("name" in sensor)         # True (checks keys)
```

### Iterating over dictionaries

```python
readings = {"A": 0.12, "B": 0.98, "C": 0.13}

for name, value in readings.items():
    print(name, value)

print(list(readings.keys()))    # ['A', 'B', 'C']
print(list(readings.values()))  # [0.12, 0.98, 0.13]
```

### Dictionary comprehensions

```python
readings = {"A": 0.12, "B": 0.98, "C": 0.13}
anomalies = {
    name: value for name, value in readings.items()
    if value > 0.5
}
print(anomalies)  # {'B': 0.98}
```

**Remember:** `dictionary["missing_key"]` raises `KeyError`. Use `get()` when a key might not exist.

---

## 7. External libraries

Libraries provide existing functions and types that make programs more useful. Python has a standard library, and extra packages can be installed separately.

### Importing modules

```python
import math
print(math.sqrt(25))  # 5.0
print(math.pi)

import math as m
print(m.ceil(3.2))    # 4

from math import sqrt
print(sqrt(81))       # 9.0
```

- `import module`: keeps the module name as a namespace.
- `import module as alias`: gives it a shorter name.
- `from module import function`: imports a specific name.
- Avoid `from module import *`, which can hide where names came from or cause naming conflicts.

### Learn an unfamiliar object

```python
import math

print(type(math))
print(dir(math))
help(math.sqrt)
```

`type()` tells you what kind of object you have. `dir()` lists available attributes and methods; `help()` provides documentation.

### Operator overloading

Operators such as `+` can have different behavior for different object types.

```python
print(1 + 2)           # 3
print("A" + "B")       # AB
print([1, 2] + [3, 4]) # [1, 2, 3, 4]
```

For example, NumPy arrays use `+` for element-by-element addition of compatible arrays. This matters when switching from Python lists to numerical libraries.

```python
# Requires NumPy to be installed.
import numpy as np

a = np.array([1, 2])
b = np.array([3, 4])
print(a + b)  # [4 6]
```

### Extra: useful for local VS Code projects

The following commands go in the terminal, **not inside a Python file**.

```powershell
python --version
python -m pip --version
python -m pip install numpy
```

Only install a package when the project needs it. Ideally, use a separate virtual environment for each project.

Common libraries for future projects:

| Library | Use |
| --- | --- |
| math, statistics | Mathematics and basic statistics (built in) |
| NumPy | Numerical arrays and calculations |
| pandas | Working with tables and datasets |
| Matplotlib | Plotting and visualizing data |
| TensorFlow | Building machine-learning models |

**Remember:** Installing a library and importing it are different steps. Install into the Python environment that actually runs your script.

---

## 8. Practice mini-project: sensor anomaly detection

Combine variables, lists, loops, conditions and functions in one small program.

```python
readings = [0.12, 0.15, 0.11, 0.98, 0.13]
threshold = 0.5

for r in readings:
    if r > threshold:
        print("anomaly detected:", r)
```

Expected output:

```text
anomaly detected: 0.98
```

A reusable version with a function and list comprehension:

```python
def detect_anomalies(readings, threshold=0.5):
    """Return the readings that exceed the threshold."""
    return [r for r in readings if r > threshold]

readings = [0.12, 0.15, 0.11, 0.98, 0.13]
anomalies = detect_anomalies(readings)
print("Anomalies:", anomalies)
print("Anomaly count:", len(anomalies))
print(f"Average reading: {sum(readings) / len(readings):.3f}")
```

Output:

```text
Anomalies: [0.98]
Anomaly count: 1
Average reading: 0.298
```

This is a threshold-based detector, not a trained AI model. It is a useful foundation for later work with actual sensor data and anomaly-detection models.

Try these without copying a solution:

1. Change the threshold to 0.1, then predict the output.
2. Write code to collect readings below or equal to the threshold.
3. Modify the function to return the indices of anomalous readings using `enumerate()`.
4. Store the names of sensors and their readings in a dictionary, then flag the abnormal sensors.
5. Handle an empty readings list without dividing by zero.

---

## 9. Quick reference and debugging

### Which data type should I use?

| Type | Example | Good for |
| --- | --- | --- |
| int | `42` | Counts and indices |
| float | `3.3` | Sensor measurements |
| bool | `True` | States and decisions |
| str | `"Sensor A"` | Labels and text |
| list | `[1, 2, 3]` | Ordered, changeable data |
| tuple | `(1, 2)` | Fixed ordered data |
| dict | `{"A": 3.3}` | Values associated with names |

### Common errors

| Error | Usually means |
| --- | --- |
| SyntaxError | Invalid Python syntax (missing colon, bracket, etc.) |
| IndentationError | Incorrect indentation |
| NameError | A variable or function name is undefined |
| TypeError | An operation was used with incompatible types |
| ValueError | A value is unsuitable, even though its type is accepted |
| IndexError | An index is outside a sequence |
| KeyError | A dictionary key does not exist |
| ZeroDivisionError | Division by zero |
| ModuleNotFoundError | A module could not be imported in this environment |
| AttributeError | An object lacks the method or attribute requested |

Read the last line of an error traceback first, find the indicated line in your file, inspect variables with `print()` or `type()`, then change one thing at a time.

### Essential patterns

```python
# Define values, compute a result, and display it.
x = 10
print(x)

# Define and call a function.
def double(x):
    return x * 2

# Check a condition.
if x > 5:
    print("Greater than five")

# Repeat an action.
for item in [1, 2, 3]:
    print(item)

# Filter values.
positive = [n for n in [-1, 2, 3] if n > 0]
```

### Self-check before moving on

- [ ] I understand the difference between a variable and a value.
- [ ] I can write a function and explain its return value.
- [ ] I can combine comparison operators with Boolean logic.
- [ ] I can index, slice and modify a list.
- [ ] I can write loops and list comprehensions.
- [ ] I can use common string methods and access a dictionary.
- [ ] I know how to import a module and look up its functions.
- [ ] I can run a Python script locally and read an error message.

---

**References:** [Kaggle Learn — Python](https://www.kaggle.com/learn/python) (course structure), [Python 3.11 tutorial](https://docs.python.org/3.11/tutorial/) (further reading), [Python built-in functions](https://docs.python.org/3.11/library/functions.html) (lookup reference).

These are independent revision notes, not a transcript or an official Kaggle handout.
