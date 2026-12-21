/*=============================================================================
  04_svy_rae_r1.do  --  Primera revisión RAE (informe del árbitro, 14-nov-2026)

  Requiere: datos/processed/enemdu_2025_rae_r1.csv, generado por
            codigo/python/clean_data_rae_r1.py.
  Escribe en resultados/stata/.

  Decisiones del investigador (21-dic-2026):
    - Muestra: ocupados de 22 a 65 años, p10a = 8 o 9, con título (p12a = 1).
    - Medida normativa principal según el título (Overeducation_Title).
  Comentario del árbitro atendido en cada bloque: [C#].
=============================================================================*/
version 18
clear all
set more off
capture which esttab
if _rc ssc install estout, replace

* Ejecutar desde la carpeta raíz del repositorio (o cambiar la ruta):
local root "`c(pwd)'"
local data "`root'\datos\processed\enemdu_2025_rae_r1.csv"
local out  "`root'\resultados\stata"
capture mkdir "`root'\resultados"
capture mkdir "`out'"
capture confirm file "`data'"
if _rc {
    display as error "Falta `data'. Ejecuta antes clean_data_rae_r1.py."
    exit 601
}
cd "`root'"
log using "`out'\04_svy_rae_r1.log", replace text

import delimited "`data'", varnames(1) case(preserve) clear
* Sector: secciones CIIU Rev. 4 (Sector_CIIU4), referencia 13 = enseñanza.
svyset upm [pweight=fexp], strata(estrato) vce(linearized) singleunit(centered)

gen byte S   = Sample_R1 == 1
gen byte SW  = S & WageSample == 1
gen byte SI  = S & IncomeSample == 1
gen byte SH  = SW & !missing(lHourlyIncome_real)
gen byte NSW = S & WageEarner == 0
gen byte PublicAny = inlist(EmpCat, 1, 2)

* Medidas: principal y sensibilidades
local measures Overeducation_Title Overeducation_RM Overeducation_Mode
local sens     Overeducation_G13 Overeducation_Strict Overeducation_RM_Age Overeducation_Mode_Age

*--- [C2a] Tamaños de muestra --------------------------------------------------
foreach s in S SW NSW SI SH {
    quietly count if `s'
    display "N `s' = " r(N)
}

*--- [C1d, C2b, C2c, C5] Prevalencias por muestra, con y sin ponderar ----------
tempname P
postfile `P' str24 sample str32 measure double est se lo hi unw using "`out'\prevalencias.dta", replace
foreach s in S SW NSW SI {
    foreach dep in `measures' `sens' {
        quietly svy, subpop(`s'): mean `dep'
        local b = _b[`dep']
        local e = _se[`dep']
        quietly summarize `dep' if `s'
        post `P' ("`s'") ("`dep'") (100*`b') (100*`e') (100*(`b'-1.96*`e')) (100*(`b'+1.96*`e')) (100*r(mean))
    }
}
postclose `P'
preserve
use "`out'\prevalencias.dta", clear
export delimited using "`out'\prevalencias.csv", replace
restore

* [C2c] Asalariados frente a no asalariados: características
foreach v in Age Woman Schooling University Rural HealthSocialSecurity {
    svy, subpop(S): mean `v', over(WageEarner)
}
* [C1d] Distribución por gran grupo y por nivel de título
svy, subpop(S): proportion MajorGroup, over(University)
* [C5] Composición con y sin ponderar
foreach v in Regional Rural EmpCat {
    svy, subpop(S): proportion `v'
    tab `v' if S
}

*--- [C3] Logit: especificación con características de la persona -------------
* Edad y experiencia entran con notación de factor para que margins combine
* el término lineal y el cuadrático; las binarias entran con i.
local persona c.Age##c.Age i.Woman i.University i.Foreing i.Cohabitation i.Single ///
    i.Black i.Indigen i.HalfBlood i.Rural ib1.Regional
local puesto  i.HealthSocialSecurity ib3.EmpCat i.training ib13.Sector_CIIU4 ///
    c.Experience##c.Experience

* [C3c] La medida normativa con y sin escolaridad; RM sin escolaridad (mecánica)
eststo clear
svy, subpop(S): logit Overeducation_Title c.Schooling `persona'
eststo L_tit_P_esc
margins, dydx(*) subpop(S) post
eststo A_tit_P_esc
svy, subpop(S): logit Overeducation_Title `persona'
eststo L_tit_P
margins, dydx(*) subpop(S) post
eststo A_tit_P
svy, subpop(S): logit Overeducation_RM `persona'
eststo L_rm_P
margins, dydx(*) subpop(S) post
eststo A_rm_P
* [C3b] RM-Moda
svy, subpop(S): logit Overeducation_Mode `persona'
eststo L_mo_P
margins, dydx(*) subpop(S) post
eststo A_mo_P

* [C3d, C3f] Con características del puesto (categorías excluyentes; ref. privado)
svy, subpop(S): logit Overeducation_Title c.Schooling `persona' `puesto'
eststo L_tit_J_esc
margins, dydx(*) subpop(S) post
eststo A_tit_J_esc
svy, subpop(S): logit Overeducation_Title `persona' `puesto'
eststo L_tit_J
margins, dydx(*) subpop(S) post
eststo A_tit_J
svy, subpop(S): logit Overeducation_RM `persona' `puesto'
eststo L_rm_J
margins, dydx(*) subpop(S) post
eststo A_rm_J
svy, subpop(S): logit Overeducation_Mode `persona' `puesto'
eststo L_mo_J
margins, dydx(*) subpop(S) post
eststo A_mo_J

esttab L_* using "`out'\logit_coeficientes.csv", replace b(5) se(5) star(* 0.10 ** 0.05 *** 0.01) ///
    scalars(N N_sub) mtitles noomitted nobaselevels
esttab A_* using "`out'\logit_AME.csv", replace b(5) se(5) star(* 0.10 ** 0.05 *** 0.01) ///
    mtitles noomitted nobaselevels

*--- [C3e, Apéndice] Interacciones, efectos en probabilidad (Ai y Norton, 2003) --
foreach dep in Overeducation_Title Overeducation_RM {
    svy, subpop(S): logit `dep' `persona' `puesto' i.Woman#i.Rural i.Indigen#i.PublicAny
    * Diferencia en el efecto de ser mujer entre rural y urbano (pp)
    margins r.Woman, at(Rural=(0 1)) contrast(atcontrast(r) effects) subpop(S)
    * PublicAny es función de EmpCat: no admite at() contrafactual; se usa over()
    margins r.Indigen, over(PublicAny) subpop(S) post
    lincom _b[r1vs0.Indigen@1.PublicAny] - _b[r1vs0.Indigen@0.PublicAny]
}
* Tamaño efectivo de Kish del subgrupo indígena en empleo público
preserve
keep if S & Indigen == 1 & PublicAny == 1
quietly summarize fexp
local sw = r(sum)
gen double fexp2 = fexp^2
quietly summarize fexp2
display "Indígena x público: N = " _N ", Kish n_ef = (sum w)^2/sum w^2 = " (`sw'^2)/r(sum)
restore

*--- [C6] Ecuaciones de salarios con controles crecientes ---------------------
local w1 c.Schooling c.PotentialExperience##c.PotentialExperience i.Woman i.University ///
    i.Foreing i.Cohabitation i.Single i.Black i.Indigen i.HalfBlood
local w2 `w1' i.Rural ib1.Regional ib1.mes
local w3 `w2' i.HealthSocialSecurity ib3.EmpCat i.training ib13.Sector_CIIU4 ///
    c.Experience##c.Experience
eststo clear
foreach dep in `measures' {
    forvalues k = 1/3 {
        svy, subpop(SW): regress lIncome_real i.`dep' `w`k''
        eststo W`k'_`dep'
    }
}
* Sensibilidad: regla 1-3 anterior y regla estricta con la especificación completa
foreach dep in Overeducation_G13 Overeducation_Strict {
    svy, subpop(SW): regress lIncome_real i.`dep' `w3'
    eststo W3_`dep'
}
esttab W* using "`out'\salarios_mensuales.csv", replace b(5) se(5) star(* 0.10 ** 0.05 *** 0.01) ///
    scalars(N N_sub r2) mtitles keep(1.Overeducation* Schooling) nobaselevels

* [C6] Prueba formal de igualdad de las tres brechas (especificación 3)
local i 0
foreach dep in `measures' {
    local ++i
    regress lIncome_real i.`dep' `w3' [iweight=fexp] if SW
    estimates store E`i'
}
suest E1 E2 E3, svy
test [E1_mean]1.Overeducation_Title = [E2_mean]1.Overeducation_RM
test [E1_mean]1.Overeducation_Title = [E3_mean]1.Overeducation_Mode, accumulate

* [C6] Salario por hora y horas trabajadas (por qué la brecha por hora es mayor)
eststo clear
foreach dep in `measures' {
    svy, subpop(SH): regress lHourlyIncome_real i.`dep' `w3'
    eststo H_`dep'
    svy, subpop(SW): mean Hours, over(`dep')
}
esttab H_* using "`out'\salarios_hora.csv", replace b(5) se(5) star(* 0.10 ** 0.05 *** 0.01) ///
    scalars(N N_sub r2) mtitles keep(1.Overeducation*) nobaselevels

*--- [C8] ORU -----------------------------------------------------------------
eststo clear
svy, subpop(SW): regress lIncome_real c.Schooling_Required c.Years_Overeducation ///
    c.Years_Undereducation c.PotentialExperience##c.PotentialExperience i.Woman i.University ///
    i.Foreing i.Cohabitation i.Single i.Black i.Indigen i.HalfBlood i.Rural ib1.Regional ib1.mes ///
    i.HealthSocialSecurity ib3.EmpCat i.training ib13.Sector_CIIU4 c.Experience##c.Experience
eststo ORU
lincom Years_Overeducation - Schooling_Required
count if SW & Years_Undereducation > 0
count if SW & Years_Undereducation >= 1
esttab ORU using "`out'\oru.csv", replace b(5) se(5) star(* 0.10 ** 0.05 *** 0.01) ///
    scalars(N N_sub r2) keep(Schooling_Required Years_Overeducation Years_Undereducation)

*--- [C5] Estimaciones sin ponderar, errores agrupados por UPM -----------------
eststo clear
foreach dep in `measures' {
    regress lIncome_real i.`dep' `w3' if SW, vce(cluster upm)
    eststo U_`dep'
    logit `dep' `persona' if S, vce(cluster upm)
    eststo UL_`dep'
}
esttab U_* using "`out'\sin_ponderar_salarios.csv", replace b(5) se(5) star(* 0.10 ** 0.05 *** 0.01) ///
    keep(1.Overeducation*) nobaselevels mtitles
esttab UL_* using "`out'\sin_ponderar_logit.csv", replace b(5) se(5) star(* 0.10 ** 0.05 *** 0.01) ///
    mtitles nobaselevels

*--- [C10 menor] Robustez de ingresos con independientes ----------------------
eststo clear
foreach dep in `measures' {
    svy, subpop(SI): regress lIncome_real i.`dep' `w2'
    eststo I_`dep'
}
esttab I_* using "`out'\ingresos_ampliada.csv", replace b(5) se(5) star(* 0.10 ** 0.05 *** 0.01) ///
    keep(1.Overeducation*) nobaselevels mtitles

log close
