Aproximácia povrchu Delaunayovou trianguláciou a následne po častiach lineárnou funkciou (piecewise linear function).

Obsahuje súbor s dátami .txt a .py súbor s aproximáciou - dátový súbor sa skladá z 4999 riadkov a 3 stĺpcov. Jednotlivé stĺpce sú súradnice bodov - 2 horizontálne a 1 výšková (3. stĺpec).

Program obsahuje optimalizačnú úlohu v cvxpy na vypočítanie koeficientov X pre funkciu na aproximáciu, načítanie dát a ich trianguláciu, vyhodnotenie výsledkov pre rôzne počty "mriežkových bodov" (mesh points), použitých pri aproximácii.

Vyhodnotenie výsledkov je v podobe grafov - RMSE podľa rastúceho počtu mesh points a jednotlivé 3D grafy pre originálne výšky, vypočítané výšky po aproximácii a pre triangulovaný povrch (simplexy).
