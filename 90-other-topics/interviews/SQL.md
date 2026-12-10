1. [*Order of execution of a Query*](https://sqlbolt.com/lesson/select_queries_order_of_execution)
	1. `FROM/JOIN` $\rightarrow$ `WHERE` $\rightarrow$ `GROUP BY` $\rightarrow$ `HAVING` $\rightarrow$ `SELECT` $\rightarrow$ `DISTINCT` $\rightarrow$ `ORDER BY` $\rightarrow$ `LIMIT/OFFSET`
	2. Accessing aliases
		1. **Table aliases** are born in `FROM`, so they’re available everywhere after that: `WHERE`, `GROUP BY`, `HAVING`, `SELECT`, `ORDER BY`. 
		2. **Column aliases** are born in `SELECT`, and `SELECT` runs _after_ `WHERE`, `GROUP BY`, and `HAVING` — so in strict logical order they can’t be referenced there. The value doesn’t exist yet at that stage.
			1. `ORDER BY` runs _after_ `SELECT`, so column aliases are legal there. That’s the one place the standard guarantees it.

### Syntax
1. Multiple order by: `ORDER BY column1 ASC, column2 DESC` 
2. Multiple `WHERE` conditions: `AND`, `OR` and `()`.
3. https://www.hackerrank.com/challenges/earnings-of-employees/
4. [Top Competitors](https://www.hackerrank.com/challenges/full-score/) $\star$
	1. Hint: use alias; group by multiple columns; which hacker_id to use
> [! ]- answer
> ```SQL
> SELECT s.hacker_id, h.name
FROM Submissions s
JOIN Hackers h       ON s.hacker_id = h.hacker_id
JOIN Challenges c   ON s.challenge_id = c.challenge_id
JOIN Difficulty d   ON c.difficulty_level = d.difficulty_level
WHERE s.score = d.score
GROUP BY s.hacker_id, h.name
HAVING COUNT(DISTINCT s.challenge_id) > 1
ORDER BY COUNT(DISTINCT s.challenge_id) DESC, s.hacker_id ASC;
> ```

## Topics
### `GROUP BY`
1. group is a sub-table (a sub-DataFrame, in pandas terms) carved out of the original table, with one special property: **the grouping-key columns hold the same value in every row of it**, while all other columns vary row by row. 
2. That's literally true in pandas, where the group _is_ a DataFrame you can hold and inspect. In SQL the shape is identical — the engine forms the same sub-tables — the only difference is you never get to hold one: the sub-table exists just long enough for the aggregates to scan it and collapse it into one output row, then it's discarded.
3. What can I `SELECT/HAVING` after `GROUP BY`?
	1. ****The grouping columns themselves**** (or expressions built   from them) — every row in the group shares their values,  so there's a single well-defined value to show.
	2. ****Aggregates over any column you like**** — `MIN(w.coins_needed)`,   `COUNT(*)`, `SUM(...)`, including columns that play no   part in the grouping. The aggregate is what collapses many   values into one, which is exactly what a group row needs.
	3. **Aggregates over any per-row expression, not just a bare   column** (added Dec 9). Before aggregation touches it, each   row can pass through any row-level computation: CASE WHEN,   arithmetic, string functions, COALESCE, casts —   `SUM(CASE WHEN amount > 0 THEN amount ELSE 0 END)`,   `AVG(price * quantity)`, `COUNT(DISTINCT UPPER(country))`.   Two-step order inside the group: (1) the expression is   computed for each row, producing a stream of values;   (2) the aggregate collapses that stream into the one   number the group may show. The boundary: the expression's  ingredients must all be per-row values from the current   row. An aggregate inside the expression (`SUM(COUNT(*))`,   a CASE testing `SUM(x)`) asks for a group-level value at   the row level, where it doesn't exist yet — illegal.
4. Example: in the following, inside a `GROUP BY challenge_counts` query, every SELECT item must be the grouping column or an aggregate that collapses the group's rows to one value — so the CASE must be wrapped in an aggregate.
```SQL
SELECT MAX(CASE WHEN challenge_counts = (SELECT MAX(challenge_counts) FROM hacker_w_counts) THEN 1 ELSE 0 END) AS is_max
GROUP BY challenge_counts
```
5. Counter example: the `skill` in `HAVING` is a bare non-grouping column--it will fail
```SQL
SELECT candidate_id
FROM candidates
GROUP BY candidate_id
HAVING skill IN ('Python', 'Tableau', 'PostgreSQL');
```

## groupby intuition: Pandas vs SQL #TODO 
1. **Pandas — a group is a *thing*.**
	`groupby` builds an object that holds each group as its own sub-DataFrame. The group persists and can be reached into: inside `apply`, the function receives the whole group (all rows, all columns), and `group['skill']` is a real Series of every value in the group. Aggregation happens when *you* choose to collapse it (`agg`, `transform`, ...).
2. **SQL — a group is a *stage*.**
	`GROUP BY` creates no group object. It is a collapsing step in a pipeline whose output is exactly **one row per group**. The group's rows are consumed during the collapse, so after grouping a column can be named in only two forms:
	1. the grouping key (constant within the group), or
	2. inside an aggregate (`COUNT(DISTINCT skill)`, `SUM(...)`) — *the aggregate does the reaching-in, row by row, while the rows still exist*, and returns one scalar. See e.g. [[#^b3e785]]
3. **Where the confusion comes from.**
	The pandas instinct "the group has a `skill` column, so I can test it" fails in SQL: there is no group left to ask. `HAVING skill IN (...)` tests a bare column at group level, where it has no single value — hence the error. 

---
### `CASE`-- SQL's if/then
1. Evaluated top to bottom; **first true WHEN wins** — order matters when conditions overlap (put the most specific condition first). E.g.,:
```SQL
CASE 
WHEN weight > 250 THEN 'over 250' 
WHEN weight > 200 THEN '201-250' 
WHEN weight > 175 THEN '176-200' 
ELSE '175 or under' END AS weight_group
```
3. When to use `CASE WHEN` over `WHERE`?
4. Use cases
	1. in SELECT (w/ or w/o aggregation) -- create new column
	2. in WHERE -- conditional filtering. E.g., `WHERE CASE WHEN platform = 'Instagram' THEN followers >= 500000 WHEN platform = 'Twitter' THEN followers >= 200000 ELSE followers >= 100000 END;`
	3. in any aggregation function. E.g., `SUM(CASE WHEN cost > 0 THEN cost END)`.
5. References
	1. [REF 1](https://www.thoughtspot.com/sql-tutorial/sql-case#TS-sql-editor-section)
	2. [DataLemur](https://datalemur.com/sql-tutorial/sql-case-statement)--good summary on usecases

### CTEs (Common Table Expressions) and subqueries
## Topics
### Group BY
1. `GROUP BY 1` means “group by the **1st column in the SELECT list**” — counting positions, not a column named “1”.
```SQL
SELECT CASE WHEN year = 'FR' THEN 'FR' 
WHEN year = 'SO' THEN 'SO' 
WHEN year = 'JR' THEN 'JR' 
WHEN year = 'SR' THEN 'SR' 
ELSE 'No Year Data' END AS year_group, COUNT(1) AS count 
FROM benn.college_football_players 
GROUP BY 1
/*or: GROUP BY year_group */
```
### CASE
1. `CASE` *inside* of aggregate functions. 
```SQL
SELECT state, COUNT(CASE WHEN year = 'FR' THEN 1 ELSE NULL END) AS fr_count, 
COUNT(CASE WHEN year = 'SO' THEN 1 ELSE NULL END) AS so_count, 
COUNT(CASE WHEN year = 'JR' THEN 1 ELSE NULL END) AS jr_count, 
COUNT(CASE WHEN year = 'SR' THEN 1 ELSE NULL END) AS sr_count,
COUNT(1) AS total_players
FROM benn.college_football_players
GROUP BY state
ORDER BY total_players DESC
``` 
> `GROUP BY` before `COUNT(CASE WHEN...)`, so we have counts by state. Great!
![[Pasted image 20261129212939.png|600]]
3. Datetime
	1. `EXTRACT(MONTH FROM date)` -- just the month value
	2. `DATE_TRUNC('month', date)` -- round to first day of the month
### Window Function
1. `ORDER BY` [running example](https://datalemur.com/sql-tutorial/sql-aggregate-window-functions)
	1. **No ORDER BY in OVER → frame = whole partition.**   `SUM(spend) OVER (PARTITION BY user_id)` = 107.43 on every row;   `COUNT(*) OVER (PARTITION BY user_id)` = 3 on every row;   `MIN(spend) OVER (PARTITION BY user_id)` = 7.99 on every row.   This is why COUNT/MIN/MAX __look__ whole-partition — they are,   only when the frame is.
	2. **ORDER BY in OVER, no explicit frame → default frame = start   through current row (prefix / running).**   `SUM(spend) OVER (PARTITION BY user_id ORDER BY transaction_date)`   = 7.99, 42.48, 107.43 (running total);   COUNT = 1, 2, 3 (running count);   MIN/MAX = min/max __so far__, not of the whole partition.   Adding ORDER BY silently turns a partition-wide aggregate into   a prefix aggregate.
	3. **Explicit sliding frame → true rolling window.**   `AVG(spend) OVER (PARTITION BY user_id ORDER BY transaction_date   ROWS BETWEEN 1 PRECEDING AND CURRENT ROW)` = 7.99, 21.24, 49.72   — a 2-row moving average.
### MISC
1. `JOIN`
	1. `CROSS JOIN`. [Example](https://datalemur.com/questions/sql-swapped-food-delivery). $[A;B] \text{  CROSS-JOIN } [1;2] \rightarrow [A\ 1; A\ 2;B\ 1; B\ 2]$.
## Sample problems to redo
#### [Ollivander's Inventory"]()
Schemas:
- `Wands(id, code, coins_needed, power)` — one row per physical wand.
- `Wands_Property(code, age, is_evil)` — one row per code; the join on `code` gives each wand its age and evil status (`is_evil` 0/1).
Task:
- consider only **non-evil** wands. Group them by **(age, power)**. Within each group find the cheapest price. Output **every** non-evil wand whose price equals the cheapest price of its own (age, power) group — columns `id, age, coins_needed, power` — sorted by power descending, then age descending. (Ties: if two wands in a group share the minimum price, both are output.)
Why this problem is the archetype:
- the output needs a *member-level* column (`id`) selected by a *group-level* aggregate (the group's MIN price). Plain `GROUP BY age, power` gives the minima but collapses each group to one row and discards which wand achieved the minimum — and `id` is neither a grouping column nor an aggregate, so it cannot legally appear.  
> [! ]- solution
> Three standard mechanisms bridge member level and group level:
> ### Solution 1 — correlated subquery
> Compute the group minimum on demand, per row; keep rows whose price matches it.
> ```sql
> SELECT w.id, p.age, w.coins_needed, w.power
> FROM Wands w
> JOIN Wands_Property p
>   ON w.code = p.code
> WHERE p.is_evil = 0
>   AND w.coins_needed = (
>       SELECT MIN(w2.coins_needed)
>       FROM Wands w2
>       JOIN Wands_Property p2
>         ON w2.code = p2.code
>       WHERE p2.is_evil = 0
>         AND p2.age = p.age
>         AND w2.power = w.power
>   )
> ORDER BY w.power DESC, p.age DESC;
> ```
> Notes: the inner query is *correlated* — it is parameterised by the outer row's age and power (`p2.age = p.age`, `w2.power = w.power`). `is_evil = 0` must appear in **both** queries, otherwise a cheap evil wand would set the minimum and knock out the cheapest non-evil wand.
> ### Solution 2 — GROUP BY + join back (CTE)
> Compute all group minima once, then match the original rows against them to recover the ids. The two steps mirror the problem's two sentences: "cheapest price per age/power" → "the wands at that price".
> ```sql
> WITH mins AS (
>   SELECT p.age AS age, w.power AS power,
>          MIN(w.coins_needed) AS min_coins
>   FROM Wands w
>   JOIN Wands_Property p ON w.code = p.code
>   WHERE p.is_evil = 0
>   GROUP BY p.age, w.power
> )
> SELECT w.id, p.age, w.coins_needed, w.power
> FROM Wands w
> JOIN Wands_Property p ON w.code = p.code
> JOIN mins
>   ON mins.age = p.age
>  AND mins.power = w.power
>  AND mins.min_coins = w.coins_needed
> WHERE p.is_evil = 0
> ORDER BY w.power DESC, p.age DESC;
> ```
> ## Solution 3 — window function (MIN OVER PARTITION BY)
> 
> A window aggregate computes the group minimum **without collapsing
> the rows**: every wand keeps its own row and gains its group's
> minimum as an extra column. Then filter on price = that minimum.
> (The outer query needs the subquery wrapper because WHERE runs
> before SELECT, so it cannot see the window column directly — and a
> derived table in MySQL must have an alias, here `t`.)
> 
> ```sql
> SELECT id, age, coins_needed, power
> FROM (
>   SELECT w.id AS id, p.age AS age,
>          w.coins_needed AS coins_needed, w.power AS power,
>          MIN(w.coins_needed) OVER (
>            PARTITION BY p.age, w.power
>          ) AS min_coins
>   FROM Wands w
>   JOIN Wands_Property p ON w.code = p.code
>   WHERE p.is_evil = 0
> ) t
> WHERE coins_needed = min_coins
> ORDER BY power DESC, age DESC;
> ```
> 
> ## The pattern to keep
> 
> "Rows whose value equals their group's aggregate" appears in three costumes — correlated subquery, GROUP BY + join back, window function — and they are interchangeable for MIN/MAX (and with small changes for other aggregates). Recognising the pattern matters more than which costume: GROUP BY collapses, a window annotates, a correlated subquery recomputes per row.

#### [Challenges](https://www.hackerrank.com/challenges/challenges/)
Tables: `Hackers(hacker_id, name)`, `Challenges(challenge_id, hacker_id)`.
Task: for each hacker, count the challenges they created. Output `hacker_id, name, challenge_count`, sorted by count descending, then hacker_id ascending — **excluding** hackers whose count is *neither* the maximum count *nor* unique among hackers. In other words, a hacker is kept iff:
- their count equals the maximum count, OR
- no other hacker has the same count.
Example: counts 5, 5, 3, 2, 2 → keep the two 5s (max) and the 3 (unique); drop the 2s (shared, not max). If two hackers tie at the max, both are kept (the max clause covers them).

> [! ]- solution — WHERE form (standard, preferred)
> ```sql
> WITH hacker_w_counts AS (
>   SELECT hacker_id, COUNT(*) AS challenge_counts
>   FROM Challenges
>   GROUP BY hacker_id
> )
> SELECT h.hacker_id, h.name, c.challenge_counts
> FROM hacker_w_counts c
> JOIN Hackers h ON h.hacker_id = c.hacker_id
> WHERE c.challenge_counts = (SELECT MAX(challenge_counts) FROM hacker_w_counts)
>    OR c.challenge_counts IN (
>         SELECT challenge_counts
>         FROM hacker_w_counts
>         GROUP BY challenge_counts
>         HAVING COUNT(*) = 1
>       )
> ORDER BY c.challenge_counts DESC, h.hacker_id ASC;
> ```

## Why the outer MAX in `MAX(CASE WHEN ... END) AS is_max`

The CASE is a **per-row** expression (1/0 for one hacker row).
Inside a `GROUP BY challenge_counts` query, every SELECT item
must be the grouping column or an aggregate that collapses the
group's rows to one value — so the CASE must be wrapped in an
aggregate. Because the flag depends only on the grouping column,
it is constant within each group, and any aggregate would return
the same value; MAX is chosen by convention because "MAX of a
0/1 flag" reads as "was *any* row flagged?", the general idiom.

Quantifier rule for flags: **MAX(flag) = "any", MIN(flag) =
"all"**. They coincide only when the flag is constant within the
group; when the flag varies within a group, MIN and MAX answer
different questions, so choose by the quantifier meant.

## Alias scope: what `c.challenge_counts` actually denotes
Similar 

`FROM hacker_w_counts c` makes `c` a name for the table instance,
but every *expression* mentioning the alias is evaluated in a row
context: `c.challenge_counts` is the value in the **current row**
being processed (the Python analogy: `for c in table:` — the loop
variable is one row). Consequences:

- **Scalar contexts** (WHERE, CASE, join conditions as predicates,
  correlated references) see the current row's value.
- **`AGG(c.col)` in the same query** lifts back to set level: the
  aggregate scans the column over all rows in scope (or the
  current group). No fresh copy needed.
- **Aggregation inside a subquery** needs a fresh FROM instance:
  `(SELECT MAX(challenge_counts) FROM hacker_w_counts)` opens the
  CTE anew and computes one global value. The outer alias can be
  *referenced* inside a subquery (that is correlation — e.g.
  Ollivander's `p2.age = p.age`, a per-row value), but never
  *re-opened* as a table, and never aggregated over from inside.

That is why the Challenges max-subquery names `hacker_w_counts`
and not `c`: the maximum is global (the same for every outer
row), so the subquery is non-correlated, while Ollivander's
minimum is per-group, so its subquery is correlated.

## What a join condition does: the pair model

`ON h.hacker_id = c.hacker_id` is logically a predicate over all
(h, c) pairs: output one merged row per pair that satisfies it —
conceptually a double loop. Duplication and survival both follow
from the pair model (one left row × many matching right rows =
repeated left row; no match = absent, in an inner join).
Physically the engine rarely nested-loops: hash joins,
index lookups, and sort-merge all produce the same pair set in
roughly linear time. Reason about correctness with the pair
model; the engine owns the algorithm.


### [Odd and Even Measurements](https://datalemur.com/questions/odd-even-measurements) $\star$
1. Solution below used single CTE with subquery--I did it with two CTEs at the first time. 
> [! ]- solution
> ```sql
WITH mdays AS (
  SELECT *, DATE_TRUNC('day', measurement_time) AS measurement_day,
  ROW_NUMBER() OVER (PARTITION BY EXTRACT(DAY FROM measurement_time) ORDER BY measurement_time) AS rn
  FROM measurements
)
SELECT measurement_day,
SUM(CASE WHEN rn % 2 = 1 THEN measurement_value ELSE 0 END) AS odd_sum,
SUM(CASE WHEN rn % 2 = 0 THEN measurement_value ELSE 0 END) AS even_sum
FROM mdays
GROUP BY measurement_day
ORDER BY measurement_day;
> ```

#### [Year-over-Year growth rate](https://datalemur.com/questions/yoy-growth-rate) $\star$
1. The alias `prev_year_spend` is defined in CTE- so it can be used to calculate `yoy_rate`.
	1. `current_year_spend`didn't work because it's defined in the `SELECT` *AFTER* calculation. 
2. Alias defined in the same SELECT cannot be used--in CTE, `EXTRACT(YEAR FROM transaction_date)` is used everywhere even though `year` alias is defined.
> [! ]- solution
> ```SQL
> WITH yoy_cte AS (
> SELECT *, EXTRACT(YEAR FROM transaction_date) AS year,
> LAG(spend) OVER (PARTITION BY product_id ORDER BY EXTRACT(YEAR FROM transaction_date)) AS prev_year_spend
> FROM user_transactions
> ORDER BY product_id, year
> )
> SELECT year, product_id, spend AS curr_year_spend,
> ROUND((spend - prev_year_spend)/prev_year_spend * 100, 2) AS yoy_rate
> FROM yoy_cte;
> ```

#### [Highest grossing item](https://datalemur.com/questions/sql-highest-grossing)
1. Good example of using `RANK` after `GROUP BY`.
2. I mistakenly used `rank` as column alias--it collides with function name.
> [! ]- solution
> ```SQL
> WITH cte AS (
> SELECT category, product, 
> SUM(spend) AS total_spend,
> RANK() OVER (PARTITION BY category ORDER BY SUM(spend) DESC) AS spend_rank
> FROM product_spend
> WHERE EXTRACT(YEAR FROM transaction_date) = 2022
> GROUP BY category, product
> )
> SELECT category, product, total_spend
> FROM cte
> WHERE spend_rank <= 2;
> ```

#### [Average posts hiatus](https://datalemur.com/questions/sql-average-post-hiatus-1) $\star$
1. Good example on `timedate`
2. **`EXTRACT(DAY FROM d)`** returns a _number_: the day-of-month, 1–31. It's a part pulled out of the date. 
	1. `EXTRACT(MONTH …)` → 1–12, `EXTRACT(YEAR …)` → e.g. 2026.
3. `DATE_TRUNC('day', d)` rounds down date or timestamp into specific level of precision. 
	1.  08/03/2022 16:43:00 → 08/01/2022 00:00:00 (`DATE_TRUNC('month', ...))
	2.  08/03/2022 16:43:00 → 08/03/2022 00:00:00 (`DATE_TRUNC('day', ...)`)
4. **`DATE(ts)`** returns a _date_: the whole calendar day with the time stripped off. `DATE('2026-12-06 15:40:00')` → `2026-12-06`, still a date value you can compare, subtract, and group by.

#### [Top Three Salaries](https://datalemur.com/questions/sql-top-three-salaries)

#### [Page With No Likes](https://datalemur.com/questions/sql-page-with-no-likes)
1. use of outer JOIN
> [! ]- solution
> ```SQL
> SELECT p.page_id
> FROM pages AS p LEFT JOIN page_likes AS l
> ON p.page_id = l.page_id
> WHERE l.page_id IS NULL
> ORDER BY p.page_id;
>```

#### [SQL Filtering Practice Exercise #1](https://datalemur.com/questions/sql-filtering-practice-exercise-1)
1. Just for syntax--can you spot the errors? There are two!
```sql
SELECT * FROM customers 
WHERE age BETWEEN 18 AND 22 
AND state IN ('Victoria', 'Tasmania', 'Queensland') 
AND gender NOT NULL 
AND customer_name LIKE 'A%' OR customer_name LIKE 'B%';
```
> [! ]- answer
> - `IS NOT NULL` instead of `NOT NULL`
> - `(customer_name LIKE 'A%' OR customer_name LIKE 'B%')` on last line.

#### [Median Google Search Frequency](https://datalemur.com/questions/median-search-freq)
1. `OVER ()` runs operation over the entire dataset.
```SQL
SELECT searches, num_users, 
SUM(num_users) OVER (ORDER BY searches) AS cum_sum, 
SUM(num_users) OVER () AS total_users
```

### [Data Science Skills](https://datalemur.com/questions/matching-skills) ^b3e785
Look out for
1. Where `DISTINCT` goes
2. No explicitly `ELSE` in `CASE WHEN` defaults to `NULL`.
> [! ]- solution
> ```SQL
> WITH cte AS (
> SELECT candidate_id,
> COUNT(DISTINCT CASE WHEN skill IN ('Python', 'Tableau', 'PostgreSQL') THEN skill END) AS skill_count
> FROM candidates
> GROUP BY candidate_id
> )
> SELECT candidate_id
> FROM cte 
> WHERE skill_count = 3;
> ```

#### [supercloud customer](https://datalemur.com/questions/supercloud-customer) -- CTE

#### [Well Paid Employees](https://datalemur.com/questions/sql-well-paid-employees) -- Self Join
1. Also, ACE DS Interview 8.26. ==`s1 JOIN s2 ON s1.id != s2.id`== (Understand `JOIN` in row-wise view!)

#### ACE DS Interview 8.25 
1. `CASE WHEN` is on rows inside a frame, due to `PARTITION BY`.
```SQL
SUM(CASE WHEN type = 'send' THEN time_spent ELSE 0 END) 
OVER (PARTITION BY user_id) AS time_spent_send
```

#### ACE DS Interview 8.29
#### ACE DS Interview 8.31 -- Do not have to be fancy.
