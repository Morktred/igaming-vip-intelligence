"""Functional checks on trusted, locally shipped model artifacts; no training data.

Run from the repository: python preflight.py
Does not launch Streamlit or evaluate predictive generalization.
"""
import ast
import json
import math
from pathlib import Path
import sys

import pandas as pd
import inference as inf

ROOT = Path(__file__).resolve().parent
EXPECTED = {
    'churn': (23, .40, [36.48, 74.72, 87.19, 75.35, 63.60]),
    'reactivacion': (24, .13595235894441546, [4.51, 15.58, 37.20, 18.63, 24.94]),
}


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def reject(kind, bundle, values, message):
    try:
        inf.predict(kind, bundle, values)
    except ValueError as exc:
        require(message in str(exc), f'Unexpected validation message: {exc}')
        print(f'  PASS {kind}: {exc}')
    else:
        raise AssertionError(f'{kind}: invalid input accepted')


def parse(path):
    source = path.read_text(encoding='utf-8')
    compile(source, str(path), 'exec')
    return ast.parse(source, filename=str(path))


def main():
    app = parse(ROOT / 'app.py')
    inference = parse(ROOT / 'inference.py')
    print('PASS Python syntax')
    funcs = lambda tree: {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    a, b = funcs(app), funcs(inference)
    for name in ('outside_demo', 'check_history', 'load_bundle', 'get_categories', 'validated_row', 'predict'):
        require(ast.dump(a[name]) == ast.dump(b[name]), f'Inference implementations differ: {name}')
    for name in ('DEFAULTS', 'DEMO_RANGES', 'COUNTS', 'FILES'):
        def assignments(tree):
            return [ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id == name for t in n.targets)]
        av, bv = assignments(app), assignments(inference)
        require(bool(av) and bool(bv) and all(v == bv[0] for v in av), f'Constants differ: {name}')
    print('PASS app.py / inference.py consistency')

    # Extract only the pure helpers, without initializing Streamlit widgets.
    # The app and model files must be trusted local project artifacts.
    names = ('synthetic_profiles', '_sensitivity_ranges', 'sensitivity_ranges', 'sensitivity_results')
    bundles = {kind: inf.load_bundle(kind) for kind in EXPECTED}
    env = dict(vars(inf), math=math, bundle_for=lambda kind: bundles[kind])
    exec(compile(ast.Module(body=[a[n] for n in names], type_ignores=[]), '<app helpers>', 'exec'), env)
    for kind, (n, threshold, scores) in EXPECTED.items():
        bundle = bundles[kind]
        require(len(bundle['features']) == n and len(set(bundle['features'])) == n, f'{kind}: feature schema')
        require(set(bundle['features']) == set(inf.DEFAULTS[kind]), f'{kind}: default schema')
        require(math.isclose(float(bundle['umbral']), threshold, abs_tol=1e-10), f'{kind}: threshold')
        require(set(bundle['pipeline'].classes_) == {0, 1}, f'{kind}: classes')
        profiles = env['synthetic_profiles'](kind)
        require(len(profiles) == 5, f'{kind}: profile count')
        reloaded = inf.load_bundle(kind)
        for (label, (_, values)), expected in zip(profiles.items(), scores):
            result = inf.predict(kind, bundle, values)
            repeat = inf.predict(kind, reloaded, values)
            require(list(result['entrada'].columns) == list(bundle['features']), f'{kind}: column order')
            require(math.isfinite(result['score']) and 0 <= result['score'] <= 1, f'{kind}: score range')
            require(abs(result['score'] * 100 - expected) <= .0050001, f'{kind} {label}: score differs')
            require(result['clase'] == int(result['score'] >= threshold), f'{kind}: class rule')
            require(math.isclose(result['score'], repeat['score'], abs_tol=1e-12), f'{kind}: reload differs')
            require(not result['fuera_demo'], f'{kind} {label}: outside demo')
            print(f'  PASS {kind} {label}: {result["score"]:.2%}')
            ranges = env['sensitivity_ranges'](kind, values)
            for variable, options in ranges.items():
                _, table = env['sensitivity_results'](kind, bundle, values, variable, options)
                require(len(table) >= 2, f'{kind}: sensitivity range')
                require(table['Probabilidad estimada (%)'].between(0, 100).all(), f'{kind}: sensitivity score')
        print(f'PASS {kind}: schema, profiles, reload and sensitivity')

    c, r = bundles['churn'], bundles['reactivacion']
    cv, rv = inf.DEFAULTS['churn'], inf.DEFAULTS['reactivacion']
    require('deposito_mes' in inf.predict('churn', c, dict(cv, deposito_mes=3000))['fuera_demo'], 'churn warning')
    require('deposito_ultimo_mes' in inf.predict('reactivacion', r, dict(rv, deposito_ultimo_mes=100, delta_deposito_ultimo_mes=-500))['fuera_demo'], 'reactivation warning')
    reject('churn', c, dict(cv, dias_activos_mes=30), 'La variación implica')
    reject('churn', c, dict(cv, dias_activos_mes=30, recencia_fin_mes=10, delta_dias_activos=0), 'Días activos + recencia')
    reject('reactivacion', r, dict(rv, racha_vip_previa=4), 'La racha VIP no puede superar')
    reject('churn', c, dict(cv, bono_total_mes=0), 'El uso de bono')
    result = inf.predict('churn', c, dict(cv, venia_prev='no', antiguedad_meses=1))
    require(all(result['entrada'].iloc[0][f] == 0 for f in ('delta_dias_activos','delta_deposito','delta_ggr')), 'churn structural zeros')
    result = inf.predict('reactivacion', r, dict(rv, meses_vip_historicos=1, racha_vip_previa=1, reactivaciones_previas=0,
        nivel_vip_max_historico=rv['ultimo_nivel_vip'], deposito_promedio_historico=rv['deposito_ultimo_mes'],
        ggr_promedio_historico=rv['ggr_general_ultimo_mes'], apuesta_promedio_historico=rv['apuesta_total_ultimo_mes'],
        bono_promedio_historico=rv['bono_total_ultimo_mes'], dias_activos_promedio_historico=rv['dias_activos_ultimo_mes']))
    require(all(pd.isna(result['entrada'].iloc[0][f]) for f in ('delta_dias_activos_ultimo_mes','delta_deposito_ultimo_mes','delta_ggr_ultimo_mes')), 'reactivation structural missing values')
    print('PASS warnings, rejection rules and structural missing values')

    for filename, keys, nested in [('metricas_churn.json', ['roc_auc','ap','precision','recall','f1'], None),
                                  ('metricas_reactivacion.json', ['ROC-AUC','AP','Precisión','Recall','F1'], 'test_retrospectivo')]:
        metrics = json.loads((ROOT / filename).read_text(encoding='utf-8'))
        if nested:
            metrics = metrics[nested]
        require(all(math.isfinite(metrics[k]) and 0 <= metrics[k] <= 1 for k in keys), f'{filename}: metrics')
    print('PASS metric JSON schema and range')
    print('ALL PREFLIGHT CHECKS PASSED (synthetic inference only).')


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        print(f'PREFLIGHT FAILED: {exc}', file=sys.stderr)
        raise SystemExit(1) from exc
