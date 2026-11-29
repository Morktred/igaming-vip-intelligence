# Responsables de análisis: Julián Vega Castellón (churn) y Edwin Daniel Holguín Ángel (reactivación).
# Coordinación del despliegue: Daniel Holguin. Integración con asistencia de IA.
"""Inference on synthetic examples. No dataset or identifiers needed."""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
FILES = {'churn':'modelo_churn_vip.pkl','reactivacion':'modelo_reactivacion_vip.pkl'}
# Examples are invented, not selected from the source records. Monetary inputs use source units.
DEFAULTS = {
'churn': {'antiguedad_meses':3,'dias_activos_mes':18,'recencia_fin_mes':5,'delta_dias_activos':-3,
'deposito_mes':6000.,'retiro_mes':1200.,'tickets_mes':90,'apuesta_dep_mes':11500.,'apuesta_casino_mes':8500.,'spins_mes':250,'ggr_dep_mes':300.,'ggr_slot_mes':180.,'ggr_live_mes':-80.,'ggr_virt_mes':0.,'bono_total_mes':100.,'delta_deposito':-500.,'delta_ggr':-120.,'nivel_vip':'bronce','venia_prev':'si','cambio_nivel':'se_mantuvo','mes_mundial':'no','perfilado':'Doble Apostador Deportivas y Casino Slot','usa_bono_mes':'si'},
'reactivacion': {'meses_fuera_vip':2,'ultimo_nivel_vip':'bronce','nivel_vip_max_historico':'plata','meses_vip_historicos':3,'racha_vip_previa':2,'reactivaciones_previas':1,'dias_activos_ultimo_mes':18,'recencia_fin_ultimo_mes':5,'deposito_ultimo_mes':6000.,'retiro_ultimo_mes':1200.,'tickets_ultimo_mes':90,'apuesta_total_ultimo_mes':20000.,'spins_ultimo_mes':250,'ggr_general_ultimo_mes':400.,'bono_total_ultimo_mes':100.,'cambio_nivel_ultimo_mes':'descendio','delta_dias_activos_ultimo_mes':-3,'delta_deposito_ultimo_mes':-500.,'delta_ggr_ultimo_mes':-120.,'deposito_promedio_historico':6700.,'ggr_promedio_historico':520.,'apuesta_promedio_historico':24000.,'bono_promedio_historico':130.,'dias_activos_promedio_historico':21.}}

# Intervalos públicos de demostración: subconjuntos conservadores de los rangos
# observados. No se exportan mínimos/máximos exactos ni registros de entrenamiento.
DEMO_RANGES = {
    'churn': {
        'antiguedad_meses': (1, 9), 'dias_activos_mes': (1, 31),
        'recencia_fin_mes': (0, 25), 'delta_dias_activos': (-20, 20),
        'deposito_mes': (5000, 100000), 'retiro_mes': (0, 90000),
        'tickets_mes': (0, 12000), 'apuesta_dep_mes': (0, 1000000),
        'apuesta_casino_mes': (0, 3000000), 'spins_mes': (0, 200000),
        'ggr_dep_mes': (-70000, 80000), 'ggr_slot_mes': (-45000, 100000),
        'ggr_live_mes': (-240000, 220000), 'ggr_virt_mes': (-11000, 3000),
        'bono_total_mes': (0, 28000), 'delta_deposito': (-85000, 75000),
        'delta_ggr': (-250000, 470000),
    },
    'reactivacion': {
        'meses_fuera_vip': (1, 5), 'meses_vip_historicos': (1, 5),
        'racha_vip_previa': (1, 5), 'reactivaciones_previas': (0, 2),
        'dias_activos_ultimo_mes': (3, 31), 'recencia_fin_ultimo_mes': (0, 25),
        'deposito_ultimo_mes': (5000, 90000), 'retiro_ultimo_mes': (0, 39000),
        'tickets_ultimo_mes': (0, 12000), 'apuesta_total_ultimo_mes': (4500, 2300000),
        'spins_ultimo_mes': (0, 190000), 'ggr_general_ultimo_mes': (-24000, 220000),
        'bono_total_ultimo_mes': (0, 22000), 'delta_dias_activos_ultimo_mes': (-20, 19),
        'delta_deposito_ultimo_mes': (-44000, 39000), 'delta_ggr_ultimo_mes': (-30000, 470000),
        'deposito_promedio_historico': (5000, 57000), 'ggr_promedio_historico': (-24000, 41000),
        'apuesta_promedio_historico': (4500, 1500000), 'bono_promedio_historico': (0, 7600),
        'dias_activos_promedio_historico': (4, 31),
    },
}
COUNTS = {'antiguedad_meses', 'dias_activos_mes', 'recencia_fin_mes', 'tickets_mes',
          'spins_mes', 'delta_dias_activos', 'meses_fuera_vip', 'meses_vip_historicos',
          'racha_vip_previa', 'reactivaciones_previas', 'dias_activos_ultimo_mes',
          'recencia_fin_ultimo_mes', 'tickets_ultimo_mes', 'spins_ultimo_mes',
          'delta_dias_activos_ultimo_mes'}


def outside_demo(kind, row):
    """Devuelve atributos fuera del intervalo publicado; no certifica soporte conjunto."""
    return [f for f, (lo, hi) in DEMO_RANGES[kind].items()
            if not pd.isna(row[f]) and not lo <= float(row[f]) <= hi]


def check_history(row):
    n, streak, returns = (int(row[f]) for f in
        ('meses_vip_historicos', 'racha_vip_previa', 'reactivaciones_previas'))
    if returns == 0 and streak != n:
        raise ValueError('Sin reingresos previos, la racha debe coincidir con los meses VIP observados.')
    if returns > 0 and streak + returns > n:
        raise ValueError('La racha y los reingresos previos no son compatibles con el histórico VIP.')
    if n == 1 and row['ultimo_nivel_vip'] != row['nivel_vip_max_historico']:
        raise ValueError('Con un solo mes VIP, el nivel máximo debe coincidir con el último nivel.')
    # Un promedio histórico incluye el último mes y, cuando existe, el anterior.
    for last, avg, delta, minimum, maximum in [
        ('dias_activos_ultimo_mes', 'dias_activos_promedio_historico', 'delta_dias_activos_ultimo_mes', 1, 31),
        ('deposito_ultimo_mes', 'deposito_promedio_historico', 'delta_deposito_ultimo_mes', 0, None),
        ('ggr_general_ultimo_mes', 'ggr_promedio_historico', 'delta_ggr_ultimo_mes', None, None),
        ('apuesta_total_ultimo_mes', 'apuesta_promedio_historico', None, 0, None),
        ('bono_total_ultimo_mes', 'bono_promedio_historico', None, 0, None),
    ]:
        observed = [float(row[last])]
        if delta and streak >= 2:
            observed.append(float(row[last]) - float(row[delta]))
        # Tolerancia por redondeo del formulario a dos decimales.
        tol = 0.011 * n
        remaining = n - len(observed)
        residual = n * float(row[avg]) - sum(observed)
        if (minimum is not None and (any(v < minimum - tol for v in observed) or residual < remaining * minimum - tol)) or (maximum is not None and (any(v > maximum + tol for v in observed) or residual > remaining * maximum + tol)) or (remaining == 0 and abs(residual) > tol):
            raise ValueError(f'El promedio histórico, el último mes y su variación no son compatibles: {avg}.')

def load_bundle(kind):
    # Only load the files shipped with this app; never accept uploaded pickle files.
    return joblib.load(ROOT / FILES[kind])

def get_categories(kind,bundle):
    if kind=='churn': return bundle['categorias']
    cat=bundle['pipeline'].named_steps['prep'].named_transformers_['cat'].named_steps['ohe']
    return dict(zip(['ultimo_nivel_vip','nivel_vip_max_historico','cambio_nivel_ultimo_mes'],[list(x) for x in cat.categories_]))

def validated_row(kind,bundle,values):
    features=bundle['features']
    if set(values)!=set(features): raise ValueError('La entrada no coincide con los atributos del modelo.')
    row=dict(values)
    cats=get_categories(kind,bundle)
    for c,opts in cats.items():
        if row[c] not in opts: raise ValueError(f'Categoría inválida: {c}')
    # Validar números antes de aplicar relaciones entre atributos.
    for f in features:
        if f in cats:
            continue
        try:
            v = float(row[f])
        except (ValueError, TypeError):
            raise ValueError(f'Valor numérico inválido: {f}') from None
        structural = (kind == 'reactivacion' and f.startswith('delta_') and row['racha_vip_previa'] == 1)
        if structural and pd.isna(v):
            continue
        if not np.isfinite(v) or (f in COUNTS and not v.is_integer()):
            raise ValueError(f'Valor numérico inválido: {f}')
        if not f.startswith(('ggr_', 'delta_')) and v < 0:
            raise ValueError(f'El valor no puede ser negativo: {f}')
        row[f] = v
    if kind=='churn':
        if not (1 <= row['dias_activos_mes'] <= 31 and 0 <= row['recencia_fin_mes'] <= 30 and row['antiguedad_meses'] >= 1):
            raise ValueError('Revisa los días activos, recencia y antigüedad VIP.')
        if row['venia_prev']=='si' and row['antiguedad_meses'] < 2:
            raise ValueError('Si era VIP el mes anterior, debe tener al menos dos meses VIP.')
        if row['venia_prev']=='no':
            row['cambio_nivel']='no_aplica'
            for c in ['delta_dias_activos','delta_deposito','delta_ggr']: row[c]=0.
        elif row['cambio_nivel']=='no_aplica': raise ValueError('Si venía del mes anterior, selecciona un cambio de nivel válido.')
        if row['venia_prev']=='si' and (not 1 <= row['dias_activos_mes']-row['delta_dias_activos'] <= 31 or row['deposito_mes']-row['delta_deposito'] < 0): raise ValueError('La variación implica días activos o depósitos imposibles en el mes anterior.')
        if row['dias_activos_mes']+row['recencia_fin_mes']>31: raise ValueError('Días activos + recencia no pueden superar 31.')
        if (row['bono_total_mes']>0)!=(row['usa_bono_mes']=='si'): raise ValueError('El uso de bono debe coincidir con su importe.')
    else:
        if min(row['meses_fuera_vip'], row['meses_vip_historicos'], row['racha_vip_previa'], row['dias_activos_ultimo_mes']) < 1 or not 1 <= row['dias_activos_promedio_historico'] <= 31:
            raise ValueError('Revisa los meses y días activos del historial VIP.')
        if row['racha_vip_previa']>row['meses_vip_historicos']: raise ValueError('La racha VIP no puede superar el histórico VIP.')
        if row['reactivaciones_previas']>=row['meses_vip_historicos']: raise ValueError('Las reactivaciones anteriores deben ser menores que los meses VIP históricos.')
        ranks={'bronce':1,'plata':2,'oro':3,'diamante':4}
        if ranks[row['nivel_vip_max_historico']]<ranks[row['ultimo_nivel_vip']]: raise ValueError('El nivel máximo no puede ser menor que el último nivel.')
        if row['dias_activos_ultimo_mes']+row['recencia_fin_ultimo_mes']>31: raise ValueError('Días activos + recencia no pueden superar 31.')
        if row['racha_vip_previa']==1:
            row['cambio_nivel_ultimo_mes']='no_aplica'
            for c in ['delta_dias_activos_ultimo_mes','delta_deposito_ultimo_mes','delta_ggr_ultimo_mes']: row[c]=np.nan
        elif row['cambio_nivel_ultimo_mes']=='no_aplica': raise ValueError('Con racha de dos o más meses, selecciona un cambio de nivel válido.')
    for c in features:
        if c not in cats and not (np.isfinite(float(row[c])) or (kind=='reactivacion' and c.startswith('delta_') and pd.isna(row[c]))): raise ValueError(f'Valor numérico inválido: {c}')
    if kind == 'reactivacion':
        check_history(row)
    return row


def predict(kind,bundle,values):
    row = validated_row(kind,bundle,values)
    features = bundle['features']
    cats = get_categories(kind,bundle)
    X=pd.DataFrame([row],columns=features)
    for c,opts in cats.items():
        if kind=='churn': X[c]=pd.Categorical(X[c],categories=opts)
    model=bundle['pipeline']; idx=list(model.classes_).index(1)
    score=float(model.predict_proba(X)[0,idx]); threshold=float(bundle['umbral'])
    return {'score':score,'umbral':threshold,'clase':int(score>=threshold),'entrada':X,'fuera_demo':outside_demo(kind,row)}
