## SQLBolt
1. Exercise 1 of [page](https://sqlbolt.com/lesson/select_queries_with_joins)  $\textemdash$ just for syntax
```SQL
SELECT Title, Domestic_sales, International_sales
FROM Movies
    JOIN Boxoffice
        ON Movies.id = Boxoffice.movie_id;
```
2. Last exercise on [LEFT JOIN](https://sqlbolt.com/lesson/select_queries_with_outer_joins) $\textemdash$ keep empty buildings
> [! ]- answer
> ```SQL
> SELECT DISTINCT building_name, role 
> FROM buildings 
>   LEFT JOIN employees
   ON building_name = building;
>```
3. Last exercise on [page](https://sqlbolt.com/lesson/select_queries_with_nulls) $\textemdash$ order of execution
	1. `FROM` to `WHERE` $\rightarrow$ `SELECT` $\rightarrow$ `DISTINCT`
> [! ]- example
> ```
> /* Find the names of the buildings that hold no employees */
> SELECT DISTINCT building_name
>   FROM buildings 
>   LEFT JOIN employees
>     ON building_name = building
>   WHERE role IS NULL;
> ```
4. expressions (with aggregates)
	1. *expressions can appear anywhere a value can:  SELECT, WHERE, GROUP BY, ORDER BY...*
	2. Common aggregate functions![[Pasted image 20261127102609.png]]
	3. **`HAVING group_condition`**: constraints *applied to the grouped rows*.  In other words, if you aren't using the `GROUP BY` clause, a simple `WHERE` clause will suffice.
> [! ]- example
> ```sql
 /* total num of years employed by all engineers */
 SELECT role, SUM(years_employed)
 FROM employees
 GROUP BY role
 HAVING role = "Engineer";
> ```
5. [*Order of execution of a Query*](https://sqlbolt.com/lesson/select_queries_order_of_execution)
	1. `FROM/JOIN` $\rightarrow$ `WHERE` $\rightarrow$ `GROUP BY` $\rightarrow$ `HAVING` $\rightarrow$ `SELECT` $\rightarrow$ `DISTINCT` $\rightarrow$ `ORDER BY` $\rightarrow$ `LIMIT/OFFSET`
	2. Accessing aliases
		1. **Table aliases** are born in `FROM`, so they’re available everywhere after that: `WHERE`, `GROUP BY`, `HAVING`, `SELECT`, `ORDER BY`. 
		2. **Column aliases** are born in `SELECT`, and `SELECT` runs _after_ `WHERE`, `GROUP BY`, and `HAVING` — so in strict logical order they can’t be referenced there. The value doesn’t exist yet at that stage.
			1. `ORDER BY` runs _after_ `SELECT`, so column aliases are legal there. That’s the one place the standard guarantees it.

## HackerRank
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
1. What can I `SELECT` after `GROUP BY`?
	1. **Always allowed:**
		1. **The grouping columns themselves** (or expressions built from them) — every row in a group shares their values, so there’s a single well-defined value to show.
		2. **Aggregates over any column you like** — `MIN(w.coins_needed)`, `COUNT(*)`, `SUM(...)`, including columns that play no part in the grouping. The aggregate is what collapses many values into one, which is exactly what a group row needs.
	2. **Not allowed (in standard SQL)**:
		1. a bare column that is neither grouped nor aggregated. 
	3. Example: in the following, inside a `GROUP BY challenge_counts` query, every SELECT item must be the grouping column or an aggregate that collapses the group's rows to one value — so the CASE must be wrapped in an aggregate.
> [! ]- example -- the outer `MAX` is necessary to get a single element from a single element array.
> ```SQL
> SELECT MAX(CASE WHEN challenge_counts = (SELECT MAX(challenge_counts) FROM hacker_w_counts) THEN 1 ELSE 0 END) AS is_max
> GROUP BY challenge_counts
> ```
### `CASE`-- SQL's if/then
1. Basics:
	1. It's an *expression* that *always goes in the SELECT clause*.
	2. Must include `WHEN`, `THEN` and `END`, while optional `ELSE`.
	3. Works `AND` and `OR`.
2. Evaluated top to bottom; **first true WHEN wins** — order matters when conditions overlap (put the most specific condition first). E.g.,:
```SQL
CASE 
WHEN weight > 250 THEN 'over 250' 
WHEN weight > 200 THEN '201-250' 
WHEN weight > 175 THEN '176-200' 
ELSE '175 or under' END AS weight_group
```
3. When to use `CASE WHEN` over `WHERE`?
4. References
	1. [REF 1](https://www.thoughtspot.com/sql-tutorial/sql-case#TS-sql-editor-section)

### CTEs (Common Table Expressions) and subqueries
## TIps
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
2. `CASE` *inside* of aggregate functions. 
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

## Sample problems to redo
### [Ollivander's Inventory"]()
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

### [Challenges](https://www.hackerrank.com/challenges/challenges/)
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


### [Odd and Even Measurements](https://datalemur.com/questions/odd-even-measurements)
1. Solution below used single CTE with subquery--I did it with two CTEs at the first time. 
> [! ]- solution
> ```sql
> WITH mdays_w_rn AS (
> SELECT measurement_id, measurement_value, CAST(measurement_time AS DATE) AS measurement_day,
> ROW_NUMBER() OVER (
> PARTITION BY CAST(measurement_time AS DATE) 
> ORDER BY measurement_time) AS rn
> FROM measurements
> )
> SELECT measurement_day,
> SUM(CASE WHEN rn % 2 = 0 THEN measurement_value ELSE 0 END) AS even_sum,
> SUM(CASE WHEN rn % 2 != 0 THEN measurement_value ELSE 0 END) AS odd_sum
> FROM mdays_w_rn
> GROUP BY measurement_day;
> 
> ```

### Year-over-Year growth rate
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

### [Highest grossing item](https://datalemur.com/questions/sql-highest-grossing)
1. Good example of using `RANK` after `GROUP BY`.
2. I mistakenly used `rank` as column alias--it collides with function name.
[! ]- solution
```SQL
WITH cte AS (
SELECT category, product, 
SUM(spend) AS total_spend,
RANK() OVER (PARTITION BY category ORDER BY SUM(spend) DESC) AS spend_rank
FROM product_spend
WHERE EXTRACT(YEAR FROM transaction_date) = 2022
GROUP BY category, product
)
SELECT category, product, total_spend
FROM cte
WHERE spend_rank <= 2;
```