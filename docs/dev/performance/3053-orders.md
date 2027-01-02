# Layouts in one row: a small matrix for each thing instead of one for all pairs (2027-01-02)

*Question*: `faclay33`, `35`, `60`, `70`, `75` and `80` of MINLPLib put departments in a row so that the flows times the distances are least. Each model has a 0/1 variable for each pair (528 to 3160), the rows that make them an order (10,912 to 164,320), and up to 153,894 products. Their best listed bounds are 4.9 to 46 % below the best listed values.

*Structure*: each product that costs something has a department `r` in both of its pairs, and says whether `r` lies between two others. Seen from `r` every other one stands on one of two sides. So `r` has a vector of signs, and what the order costs at `r` is linear in the product of that vector with itself: a matrix of the size of the number of departments. What ties the matrices is that of three departments exactly one lies between the two others. The relaxations in the literature (Anjos, Kennings and Vannelli 2005; Hungerlaender and Rendl 2013) have one matrix with a row for each pair, which for 80 departments is 3161 rows; here it is 80 matrices with 79 rows. The linear relaxation of Amaral (2009) has the same variables without the matrices.

*Entry experiment*: a program outside the solver, with the triangle rows of the cut polytope in each matrix: `faclay33` and `35` closed in 30 s and 23 s, before any of it was made fast. So it was worth building.

*Built*: `orders.rs`. The order is read from the rows, whatever the columns are called and whichever way each points. The prices come from the proximal method of Povh, Rendl and Wiegele (2006) and Malick, Povh, Rendl and Wiegele (2009), with a quasi-Newton method of short memory for its smooth dual and the triangles added as they are broken. A linear cost of "a before b" is read too. A local search makes the order. The bound is proved from the prices, with an allowance for all rounding. Where the gap stays, the bound goes to the search.

*Measured* (4 threads):

| | best listed value | value here | bound here | gap | time |
|---|---|---|---|---|---|
| `faclay33` | 60704 | 60704 | 60698.8 | 8.5e-5 | 2.0 s |
| `faclay35` | 69439 | 69439 | 69438.98 | 2.2e-7 | 1.8 s |
| `faclay60` | 1511914 | 1477834 | 1477742.1 | 6.2e-5 | 42 s |
| `faclay70` | 1579344 | 1528537 | 1528392.2 | 9.5e-5 | 103 s |
| `faclay75` | 2438884 | 2393456 | 2393249.9 | 8.6e-5 | 151 s |
| `faclay80` | 2161525.5 | 2069097.5 | 2068915.6 | 8.8e-5 | 364 s |

`faclay20h`, `25`, `30` and `30h`, which are closed on their pages, take 0.3 to 1.5 s; before, each was open after 60 s, by 40 % and more.

*The literature*: layouts of 60 to 80 departments were open by 0.05 to 0.34 % after 12 to 58 hours in Hungerlaender and Rendl (2011), and Schwiddessen (2022) has many of up to 81 solved, with a method made for them. The values above are 0 to 0.06 % below those of 2011. So these six are new for MINLPLib and for a general solver, not for the problem.

*Memory*: pairs of steps of the quasi-Newton method, on four generated layouts of 36 to 56 departments: 3 took 3.2, 3.7 and 8.5 s, 12 took 4.1, 5.6 and 12.5 s, and 20 took 4.4, 6.2 and 14.8 s (the fourth stayed open with all). It is 4. The weight of the distance (5e-4 to 4e-3) and the steps between two sets of triangles (20 or 40) made no clear difference.

*Outside the library*: twelve generated layouts of 8 to 34 departments, with whole and with uneven lengths and 30 to 100 % of the flows, made after the step was finished. At 30 s and one thread:

| | proved | total time |
|---|---|---|
| with the step | 12 of 12 | 18 s |
| without | 6 of 12 | 240 s |

The six values that both have are the same.

*Checked*: a second program reads each of the six models from its `.gms` text in rational numbers, puts the order into every row, and proves the bound of the first program from its multipliers by Cholesky factors. The tests compare 24 random orders of 5 to 7 things, half of them with linear costs and costs of both signs, with all orders one by one.

*Limits*: the bound is this good for costs that are a length times a flow. With arbitrary weights it is not: of 15 such models with 8 to 22 things it closed 5, and with both signs it was 10 % and more off from 14 things on. Those are left to the search after a few rounds. Products of two pairs that share nothing are not read, nor is a model with other rows. At most 120 things.

*Verdict*: on by default, `orders = 0` switches it off. Six new proofs.
