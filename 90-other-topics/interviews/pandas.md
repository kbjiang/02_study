# Pandas notes — groupby family
Created 2026-12-06 from Kebei's questions while working the Google Dec 9 prep diagnostic pair. House reference for the pandas surface; SQL analogues given throughout (his SQL notes live in sql-*.md files).

## References
StrataScratch blog, "Python Pandas Interview Questions for Data Science" (Kebei's assessment, 2026-12-06: useful as a refresher — recognition-speed reps — even though its basics are below his question level):
- Part 1 — sorting, duplicates, aggregations, merging, calculated fields: https://www.stratascratch.com/blog/python-pandas-interview-questions-for-data-science
- Part 2 — datetime, text manipulation, apply, advanced aggregations, offsets, statistics: https://www.stratascratch.com/blog/python-pandas-interview-questions-for-data-science-part-2

## Worked example: Duplicate Job Listings (DataLemur)
Problem: count the companies that posted a listing more than once, where duplicate = same company_id, title, description.

> [! ]- solution
> ```python
> import pandas as pd
> 
> def duplicate_companies(job_listings: pd.DataFrame) -> int:
>     counts = (
>         job_listings
>         .groupby(['company_id', 'title', 'description'])
>         .size()
>         .reset_index(name='posting_count')
>     )
>     duplicates = counts[counts['posting_count'] > 1]
>     return duplicates['company_id'].nunique()
> ```

SQL mapping: groupby on the three columns = GROUP BY; `.size()` = COUNT(*) per group; the boolean filter = HAVING COUNT(*) > 1; `nunique()` = COUNT(DISTINCT company_id) over what survives. Note the answer counts
*companies*, not duplicate listings.
## groupby anatomy: keys inside, selection after
- Brackets **inside** the call are the grouping keys; a list means multiple keys: `df.groupby(['company_id', 'title'])`.
- Brackets **after** the call select which columns the groupby object carries:
```python
df.groupby('company_id')              # all other columns (DataFrameGroupBy)
df.groupby('company_id')['spend']     # one column -> SeriesGroupBy
df.groupby('company_id')[['spend']]   # one column -> DataFrameGroupBy
df.groupby('company_id')[['a', 'b']]  # several columns
```
Single `[]` vs double `[[]]` on one column = **Series vs DataFrame out** — same numbers, different container. Choose DataFrame when the next step expects one (merge, several output columns, column name preserved after reset_index). No brackets is fine for `.size()` (counts rows regardless of columns) but noisy for aggregations, since pandas tries every remaining column.
## agg vs apply vs transform — the three siblings
The dividing line is what comes back per group:

| Method      | Function receives                  | Returns                      | Output shape                          |
| ----------- | ---------------------------------- | ---------------------------- | ------------------------------------- |
| `agg`       | a Series (one column of the group) | one scalar per function      | one row per group                     |
| `apply`     | the group's whole sub-DataFrame    | scalar, Series, or DataFrame | flexible — can be many rows per group |
| `transform` | a Series (like agg)                | one value **per input row**  | same length as the original frame     |
Rule of thumb: one value per group per column → `agg`; rows in, rows (or anything irregular) out → `apply`; annotate every original row with a group statistic → `transform`. Reach for `agg` first: fastest, most predictable shape.
### agg — collapsing (SQL GROUP BY)
```python
df.groupby('company_id')['salary'].agg(['mean', 'max', 'count'])
```
Named aggregation — each keyword is one output column, defined by a `(source_column, function)` tuple; lets you aggregate the same column several ways in one pass with names you choose:

```python
df.groupby('company_id').agg(total=('spend', 'sum'), n=('spend', 'size'))
#             total   n        (index = company_id)
# company A   30.0    3
# company B    5.0    1
```

`size` vs `count` in the function slot: **size counts every row in the group** (NULLs included — the COUNT(*) analogue); **count counts non-NULL values of that column** (the COUNT(column) analogue). With a NULL spend in company A's three rows: size = 3, count = 2, sum = 30.0.
### Why .size() returns a Series but .count() a DataFrame
They measure different kinds of things. Size is a property of the *group itself* — one row-count per group, independent of any column — so the answer is one number per group and fits in a Series (with a MultiIndex if there are several grouping keys). Count is a computation *per column*: each column has its own NULL pattern, so each gets its own count per group — a group × column grid, which is two-dimensional and must be a DataFrame:
```python
df.groupby('company_id').size()
# A    3
# B    1          <- Series

df.groupby('company_id').count()
#             spend   city
# A               2      3     <- spend has a NULL in A, city doesn't
# B               1      1     <- DataFrame
```

Corollary: select one column first and count collapses back
to a Series — `df.groupby('company_id')['spend'].count()` —
because only one column remains to count. The type
difference is forced by the shape of the answer, and it is
the same distinction as SQL's COUNT(*) (rows) vs
COUNT(column) (values, per column by construction).

### MultiIndex is an index, not a container

MultiIndex and DataFrame are independent classifications:
the container is Series (one column of values) or DataFrame
(a 2-D table); the labels can be a plain Index or a
MultiIndex (several hierarchical levels) on either. All
four combinations exist. Grouping by two keys and calling
`.size()` gives a **Series with a MultiIndex** — the values
are still one number per key combination (2, 1, 1); the
MultiIndex is only the addressing scheme. `.count()` on
two keys gives a DataFrame whose row index is a MultiIndex.
Two standard conversions: `.reset_index(name='n')` turns
index levels into ordinary columns; `.unstack()` pivots the
last level into columns.

### pivot_table — groupby + unstack, packaged

`pivot_table` builds a new DataFrame by naming four things:
`index` (what becomes rows), `columns` (what becomes
columns), `values` (which column supplies the cell values),
and `aggfunc` (how to combine values when several rows land
in the same cell). `aggfunc` defaults to `'mean'` — a common
surprise.

```python
df.pivot_table(index='company_id', columns='title',
               values='spend', aggfunc='sum')
```

Mechanically it is exactly:

```python
df.groupby(['company_id', 'title'])['spend'].sum().unstack()
```

— group by two keys, aggregate, then unstack the last key
into columns. Each distinct value of `title` becomes one
column (sorted order); combinations that never occur come
out as NaN, so real solutions usually write
`.unstack(fill_value=0)`. With more than two grouping keys,
choose which level to unstack (`unstack(level='title')` or
a level number); the default is the innermost one. Only
values present in the grouped result become columns — a
value filtered out before grouping does not appear.

Contrast with sibling `.pivot()` (no `_table`): same
index/columns/values reshaping but no aggfunc — it demands
each (index, columns) combination appear at most once and
errors on duplicates. Unique per combination, just wrong
shape → `pivot`; needs aggregating into the grid →
`pivot_table`.

The tell that a problem wants this: the required output is
a grid, one column per value of some category — e.g.
**Employees With the Same Birth Month** (StrataScratch,
Hard): one row per department, one column per month
(`Month_1` … `Month_12`), 0 for empty months; skeleton
`groupby(['profession', birth_month]).size().unstack(fill_value=0)`.
SQL analogue is conditional aggregation —
`SUM(CASE WHEN title = 'Analyst' THEN spend END)` per title,
grouped by company. (Discussion 2026-12-06.)

### apply — the general tool

Use when agg cannot express the job: output keeps or
produces rows, or the logic needs several columns jointly.

```python
# top 2 rows per group — multiple rows out per group
df.groupby('category').apply(lambda g: g.nlargest(2, 'spend'))

# multi-column computation returning one value per group
df.groupby('user_id').apply(lambda g: (g['clicks'] / g['views']).mean())
```

How apply actually runs (Kebei's formulation, 2026-12-06):
`groupby(...).apply(f)` calls `f` **once per group**, and
each call receives that group's rows as a standalone object
— a DataFrame per group for a DataFrameGroupBy (original
index, all columns including the grouping column), or a
Series per group if a single column was selected after the
groupby. Inside `f` it is just a normal DataFrame/Series.
Pandas then stitches the return values back together:
scalars become a Series indexed by group key; Series and
DataFrames are concatenated (the nlargest-per-group example
returns one combined DataFrame).

Related dedicated tool: `groupby(...).filter(lambda g: ...)`
keeps or drops **whole groups** by a condition — e.g. the
row-keeping version of Duplicate Job Listings:
`df.groupby(['company_id','title','description']).filter(lambda g: len(g) > 1)`.

### transform — annotating, never collapsing (SQL window aggregate)

`transform` computes a per-group statistic but broadcasts
it back to every row, so the frame keeps its original rows
and order. It is the pandas analogue of a window aggregate
(SUM(...) OVER (PARTITION BY ...)), where SQL's GROUP BY /
pandas `agg` collapse instead.

```python
# each row annotated with its company's total spend
df['company_total'] = df.groupby('company_id')['spend'].transform('sum')

# share of company spend — the classic use: row value / group total
df['spend_share'] = df['spend'] / df.groupby('company_id')['spend'].transform('sum')

# demeaned value: how far each row sits from its group mean
df['spend_vs_avg'] = df['spend'] - df.groupby('company_id')['spend'].transform('mean')

# fill missing values with the group's median
df['spend'] = df.groupby('company_id')['spend'].transform(
    lambda s: s.fillna(s.median()))

# running total within each group (rows must be pre-sorted as wanted)
df['running'] = df.groupby('company_id')['spend'].cumsum()
```

### Scope: not groupby-only, and the unit of work is the group

`agg` is pandas' general reduce-with-a-named-function
method, not a groupby-only tool: `df.agg('sum')` reduces
each column to one total, `df.agg(['sum', 'mean'])` gives
two statistics per column, `df['spend'].agg(['min','max'])`
reduces a bare Series. (`apply` and `transform` likewise
exist on DataFrames/Series outside groupby.)

What makes the groupby family a family: the **unit of work
is the group** — the function is handed a collection of
rows at once, which is what makes group statistics (mean,
rank, quantile) computable inside it at all. Contrast the
row/value-at-a-time tools: `Series.map(f)` sees one value;
`df.apply(f, axis=1)` sees one row. The three siblings are
the three output shapes for a whole-group input: collapse
to one row (agg), expand back onto the rows (transform),
or anything else (apply).

### The three meanings of apply (Kebei, 2026-12-06)

The word `apply` is reused with three different units of
work; the axis (or the groupby in front) says which:

- `df.apply(f, axis=1)` → `f` sees **one row**, all its
  columns — combine values across columns of the same row,
  e.g. `df.apply(lambda r: r['revenue'] - r['cost'], axis=1)`
- `df.apply(f, axis=0)` (the default) → `f` sees **one
  column**, all its rows
- `df.groupby('k').apply(f)` → `f` sees **one group**, all
  its rows and columns

### apply vs transform — which one, when

They overlap in one zone: both can produce a value for
every original row. Decide on three questions:

1. **Must the output be exactly one value per input row,
   aligned to the original frame?** That is transform's
   contract — same length, same index, guaranteed; assign
   it straight into a new column. apply makes no such
   promise.
2. **Does the computation need several columns at once?**
   transform sees one Series at a time; joint multi-column
   logic needs the group's whole sub-DataFrame → apply.
3. **Does the row count change, or is the result
   irregular?** transform can never add or drop rows;
   filtering to a subset or returning top-n is apply (or
   the dedicated `filter`).

Tie-breakers in the overlap zone: prefer transform — it
takes optimised paths for built-ins (`mean`, `sum`,
`rank`, `cumsum`) instead of a Python loop over groups,
and its intent reads clearly ("annotate, don't reshape").
Mental split: transform is a *column factory* (group
statistics broadcast onto rows); apply is the *general
workshop* (anything per-group the factory cannot express,
at the price of speed and shape guarantees).

Mask vs filtered rows — the rows-out ≠ rows-in point
(Kebei's question, 2026-12-06): inside an apply lambda,
`g['spend'] > g['spend'].quantile(0.9)` is just a boolean
mask, one True/False per row. Returning the mask alone
gives back booleans, one per original row. Returning
`g[mask]` instead *uses* the mask as a boolean index,
which materialises only the passing rows — so the group
contributes fewer rows than it had, and apply's
concatenated result has rows out ≠ rows in. Cleaner
equivalent without apply — build the mask with transform
(guaranteed alignment), filter once outside the groupby:

```python
mask = df.groupby('company_id')['spend'].transform(
    lambda s: s > s.quantile(0.9))
filtered = df[mask]
```

Input for all examples above:

```text
company_id   spend
A            10
A            20
B            5
```

`transform('sum')` yields 30, 30, 5 — aligned to the three
original rows, not collapsed to two.

## pivot_table = groupby + aggregate + unstack

`pivot_table` builds a new DataFrame as a grid by naming
four things (Kebei's formulation, 2026-12-06):

```python
df.pivot_table(index='company_id', columns='title',
               values='spend', aggfunc='sum')
```

- `index` — rows (first grouping key)
- `columns` — columns (second grouping key)
- `values` — the column supplying cell values
- `aggfunc` — how to combine rows landing in the same
  cell; defaults to 'mean', which surprises people

It is literally a composition of known operations:

```python
df.groupby(['company_id', 'title'])['spend'].sum().unstack()
```

`unstack()` takes the last level of the MultiIndex (here
title) and spreads its distinct values across the top as
columns — one column per distinct value present in the
grouped result, in sorted order; a level can be chosen
explicitly with `unstack(level=...)`. Combinations that
never occur come out NaN, hence the common
`.unstack(fill_value=0)`.

`reset_index()` only demotes the ROW index — the columns
Index is left alone (Kebei, 2026-12-07). On the pivot
result, `pt.index` is the company_ids (named
`'company_id'`) and `pt.columns` is the titles (named
`'title'`); after `pt.reset_index()`, `company_id` is back
as an ordinary column under a fresh integer index, while
the titles stay as column labels and `'title'` survives as
`pt.columns.name` — the corner label in the printed table.
"Index" in pandas means the row index by default, so every
`*_index` method is row-side. Column-side handling when
needed: `pt.rename_axis(columns=None)` drops the corner
name only; a MultiIndex of columns (from a list aggfunc or
values) is flattened manually, e.g.
`pt.columns = ['_'.join(map(str, c)) for c in pt.columns]`.
The true inverse of the whole pivot — grid back to long
form, titles back into a `title` column, one row per cell —
is `melt()`, the operation to reach for when handing the
result to something expecting tidy data.

Sibling `.pivot()` (no `_table`): same reshaping but NO
aggfunc — it requires each (index, columns) combination to
appear at most once and errors on duplicates. Unique per
combination already → pivot; needs aggregating into the
grid → pivot_table.

Tell for reaching for it: the required output is itself a
grid — one column per value of some category. Real
example (StrataScratch, Hard): Employees With the Same
Birth Month — departments × months with employee counts in
the cells, 0 for empty months. The StrataScratch blog's
tutorial example is the same shape: states × months,
summed Confirmed cases.

SQL analogue: conditional aggregation —
SUM(CASE WHEN title = 'Analyst' THEN spend END) per title,
GROUP BY company (rung-3 pattern).

### pivot vs pivot_table

- `pivot(index, columns, values)` — reshape only, nothing
  computed. Requires each (index, columns) pair at most
  once; duplicates raise ValueError ("Index contains
  duplicate entries, cannot reshape"). Absence is fine
  (NaN cell).
- `pivot_table(..., aggfunc)` — reshape + aggregate;
  duplicates are the normal case. aggfunc defaults to
  'mean'; extras: fill_value, margins=True.

Rule: already one row per pair → pivot (its error doubles
as a data-quality check); raw rows need combining →
pivot_table.

```python
monthly = pd.DataFrame({
    'account_id': ['A1', 'A1', 'A2', 'A2'],
    'month':      ['2020-12', '2021-01', '2020-12', '2021-01'],
    'users':      [2, 3, 5, 5]})
monthly.pivot(index='account_id', columns='month', values='users')
# month       2020-12  2021-01
# account_id
# A1                2        3
# A2                5        5
```

User Growth Rate could NOT use pivot: raw events give many
rows per (account, month) — exactly what
aggfunc='nunique' resolves.

## NumPy essentials — the analytics subset (added 2026-12-07)

Kebei flagged NumPy as a gap: it underlies pandas (every
DataFrame column is backed by NumPy arrays) and is the
natural tool for numeric work inside an EDA task. The
interview-relevant subset is small — this is the skim list,
not the library:

**Arrays and vectorised operations.** `np.array([1,2,3])`,
`np.arange`, `np.linspace`; arithmetic applies elementwise
with no loop (`arr * 2`, `arr + other`); comparisons produce
boolean arrays used for filtering (`arr[arr > 10]`) — the
same mask idea as pandas boolean indexing.

**Aggregations, including the stats the guide names.**
`np.mean`, `np.median`, `np.std`, `np.var`, `np.min/max`,
`np.sum`; `np.percentile(x, [25, 50, 75])` for quartiles and
distribution summaries (the EDA workhorse); `axis=0/1`
controls whether an aggregation runs down columns or across
rows of a 2-D array — same axis convention as df.apply.

**Conditional selection — the np.where family.**
`np.where(cond, a, b)` is the vectorised if/else (SQL CASE
WHEN analogue; also how calculated columns are built in
pandas: `df['flag'] = np.where(df['spend'] > 100, 'high',
'low')`). `np.select([cond1, cond2], [v1, v2], default=...)`
is the multi-branch version.

**NaN handling.** Missing numerics are `np.nan`; tests use
`np.isnan(x)` (never `x == np.nan`); the `nan`-prefixed
aggregations skip them: `np.nanmean`, `np.nanmedian`,
`np.nanpercentile` — the analogue of SQL aggregates
ignoring NULLs and of pandas' skipna default.

**Sampling (ties to the guide's statistics paragraph).**
`rng = np.random.default_rng(42)`; `rng.choice(arr, size=n,
replace=False)` draws a sample; `rng.random`, `rng.normal`
for simulated data. A fixed seed makes the draw
reproducible — worth saying out loud in an interview.

**Unique values.** `np.unique(x, return_counts=True)` —
the array analogue of value_counts / GROUP BY + COUNT.

Out of scope for Dec 9: linear algebra beyond recognising
`@` / `np.dot`, broadcasting rules in depth, FFT etc.
If it is not describable as "explore or summarise a
dataset," it is not in this skim.

## Parsing datetimes with mixed formats (2026-12-07)

Since pandas 2.0, `pd.to_datetime` infers ONE format from
the first element and applies it to the whole column. A
column mixing date-only and full-timestamp strings breaks
that assumption:

```python
raw = pd.Series(['2026-12-07', '2026-12-07 14:30:00',
                 '2026-12-08', '2026-12-09 08:15:45'])
pd.to_datetime(raw, format='mixed')
# 2026-12-07 00:00:00   <- date-only lands at midnight
# 2026-12-07 14:30:00
# 2026-12-08 00:00:00
# 2026-12-09 08:15:45   dtype: datetime64[ns]
```

`format='mixed'` parses each element individually, letting
the format vary row by row. Qualifications:

- Ambiguous strings (03/04/2026 style) may be interpreted
  inconsistently per element; pin dayfirst= if the source
  convention is known. ISO-style strings are unambiguous
  and safe.
- Slower (per-element parse); irrelevant at interview
  scale, noticeable at millions of rows.
- Companion: errors='coerce' turns unparseable strings
  into NaT instead of raising, so bad rows can be counted
  and inspected afterwards.

Related dtype fact: a real datetime column shows as
datetime64[ns] in info()/dtypes — a 64-bit integer counting
nanoseconds since 1970-01-01. That is the signal the .dt
accessor (.dt.month, .dt.dayofweek, ...) works; an object
column is still strings and needs to_datetime first.

## Accessors: .dt and .str live on a Series, not the DataFrame

Type-specific operations are parked under an accessor
namespace on a Series — always select the column first
(df['date'].dt.month, df['name'].str.lower()); df.dt does
not exist. The accessor applies its operations elementwise
across the Series, vectorised.

- .dt — datetime columns only (requires datetime64[ns]).
  Parts: .year .month .day .dayofweek .hour; formatting:
  .strftime('%Y-%m'); rounding: .floor('D') / .ceil('D').
- .str — string (object) columns. .lower()/.upper();
  .contains('cafe') returns a boolean mask for filtering;
  .find('cafe') returns a position (-1 if absent);
  .split(','), .replace(...), .strip(), .len().
- .cat — the third accessor, for categorical columns
  (met less often).

A dtype/accessor mismatch is refused, so the object vs
datetime64[ns] distinction in info() output tells you
which accessor a column will accept before you start.

## explode: one row per element of a list column

`df.explode(col)` unpacks a list-valued column: each
element gets its own row, and the row's other values are
repeated. The row count grows; nothing is aggregated.

```python
orders = pd.DataFrame({
    'order_id': [1, 2],
    'items':    [['apple', 'banana'], ['pear']]})
orders.explode('items')
#    order_id   items
# 0         1   apple
# 0         1  banana
# 1         2    pear
```

Note the original index repeats too (0, 0, 1) — add
.reset_index(drop=True) if a clean index is needed.
Typical pipeline: a delimited string column is first split
into lists with .str.split(','), then exploded — the
StrataScratch blog's City With Most Amenities route.

## merge vs join (added 2026-12-07, Kebei's text)

Default to `merge` for SQL-style joins on columns — it
names the keys explicitly:

```python
result = dfe.merge(dff, on='user_id', how='inner')

# key columns with different names
result = left.merge(right, left_on='user_id',
                    right_on='id', how='inner')
```

`merge` also covers index joins when asked: left_index /
right_index=True for index-to-index, or left_on='user_id'
with right_index=True for column-to-index.

`join` is the index-oriented sibling: left.join(right)
matches index-to-index, and left.join(right.set_index(
'user_id'), on='user_id') matches left's user_id COLUMN
against right's INDEX — the on= there refers to the other
frame's index, not a column of the same name.

Rule: merge by default (clear keys; column-to-column,
index-to-index and column-to-index all expressible);
join only when an index-oriented join is specifically
wanted and brevity matters.

## Anti-join pattern (diagnostic pair, second half)

Page With No Likes (DataLemur) — pages with no likes at all:

```python
# isin version: keep pages whose id never appears in page_likes
no_likes = pages[~pages['page_id'].isin(page_likes['page_id'])]

# merge version: left join with indicator, keep 'left_only' rows
merged = pages.merge(page_likes, on='page_id', how='left', indicator=True)
no_likes = merged[merged['_merge'] == 'left_only']
```

SQL analogue: LEFT JOIN ... WHERE right key IS NULL, or
NOT EXISTS / NOT IN.

## Examples

Worked problems, kept whole so the pattern (which
operations, in which order) can be re-read as a unit.

### User Growth Rate (StrataScratch 2052, Easy, Salesforce)

Source: StrataScratch blog, "Python Pandas Interview
Questions for Data Science (Part 2)", Datetime Manipulation
section.

Problem: for each account, the growth rate of active users
for Jan 2021 over Dec 2020, where growth rate = (number of
users in Jan 2021) / (number of users in Dec 2020). Output
account_id and growth_rate.

Table sf_events: date (datetime64[ns]), account_id,
user_id — one row per user activity event.

Solution (the blog's):

```python
import pandas as pd

# Create the Year-Month indicator
sf_events['month'] = sf_events['date'].dt.strftime('%Y-%m')

# Aggregate relevant months
summ_df = sf_events[sf_events['month'].isin(['2020-12', '2021-01'])].pivot_table(
    index='account_id', columns='month', values='user_id',
    aggfunc='nunique').reset_index()

# Calculate growth rate and output relevant columns
summ_df['growth_rate'] = summ_df['2021-01'] / summ_df['2020-12']
summ_df[['account_id', 'growth_rate']]
```

Why this shape, in this note's vocabulary:

- .dt.strftime('%Y-%m') collapses each timestamp to its
  month — the datetime analogue of grouping by
  EXTRACT(YEAR/MONTH) in SQL.
- pivot_table with aggfunc='nunique' does the counting:
  one row per account, one column per month, distinct
  users in the cells (nunique, not size — repeat events by
  the same user count once).
- The pivot is what makes the final step trivial: the two
  months are side-by-side columns, so the rate is a plain
  column division after reset_index() restores account_id
  as a regular column.
- reset_index() is necessary for the *output*, not the
  division: summ_df['2021-01'] / summ_df['2020-12'] only
  touches columns, so it would work with account_id still
  an index — but summ_df[['account_id', 'growth_rate']]
  would fail with a KeyError, because an index is not a
  column. reset_index() is the move that turns the grouping
  key back into selectable data.
