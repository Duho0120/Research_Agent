"""Reviewed display intent; each executed trial owns an immutable snapshot."""
from __future__ import annotations

import re
from html import escape

EXTRA_FIELDS = {
    'interest_metrics': '추가 관심 지표',
    'focus_classes': '중점 클래스',
    'class_metrics': '중점 클래스에서 볼 지표',
}
ALIASES = {
    'macro_f1': r'macro[ _-]*f1', 'f1': r'(?<![\w-])f1(?:[ _-]*score)?',
    'recall': r'recall|재현율', 'precision': r'precision|정밀도',
    'accuracy': r'accuracy|정확도', 'rmse': r'(?<![a-z])rmse(?![a-z])',
    'mae': r'(?<![a-z])mae(?![a-z])', 'r2': r'(?<![a-z])r2(?![a-z])', 'mse': r'(?<![a-z])mse(?![a-z])',
}


def canonical(value):
    value = str(value).strip().lower().replace('-', '_').replace(' ', '_')
    return {'macro_f_1': 'macro_f1', 'f1_score': 'f1'}.get(value, value)


def direction(metric):
    return 'minimize' if canonical(metric) in {'mae', 'mse', 'rmse', 'rmsle', 'log_loss'} else 'maximize'


def metric_list(value):
    result = []
    for item in re.split(r'[,;\n]+', value or ''):
        parts = item.strip().split('|')
        if not parts[0].strip():
            continue
        key = canonical(parts[0])
        if len(parts) == 1 and key not in {*ALIASES, 'rmsle', 'log_loss', 'balanced_accuracy'}:
            raise ValueError(f'{key}: 사용자 정의 지표는 지표명|minimize 또는 지표명|maximize로 방향을 지정하세요.')
        objective = parts[1].strip() if len(parts) > 1 else direction(key)
        if objective not in {'minimize', 'maximize'}:
            raise ValueError('지표 방향은 minimize 또는 maximize를 사용하세요.')
        if key not in {entry['key'] for entry in result}:
            result.append({'key': key, 'objective': objective})
    return result


def policy(settings):
    primary = canonical(settings.get('metric', 'unknown').split(',')[0])
    return {
        'schema_version': 1,
        'primary': {'key': primary, 'objective': settings.get('direction', direction(primary))},
        'additional': metric_list(settings.get('interest_metrics', '')),
        'focus_classes': [s.strip() for s in re.split(r'[,;\n]+', settings.get('focus_classes', '')) if s.strip()],
        'class_metrics': metric_list(settings.get('class_metrics', '')),
    }


def suggest(settings):
    """Conservative clause-level suggestions, never silently saved/activated.

    Unsupported/ambiguous wording is left to the researcher. Negative clauses
    override positives for the same metric; positive priority intent is required.
    """
    text = settings.get('goal', '') + '\n' + settings.get('success_criteria', '')
    clauses = re.split(r'[.。!\n;]+|하지만|그러나|다만|반면|but\b|,\s*(?=(?:Recall|Precision|MAE|RMSE|Accuracy)\b)', text, flags=re.I)
    selected, rejected, focus = [], set(), []
    classes = [s.strip() for s in re.split(r'[,;\n]+', settings.get('focus_classes', '')) if s.strip()]
    # Label definitions provide candidate names, never activate them by themselves.
    classes += re.findall(r'(?:^|[,;\n])\s*[^=,:\n]+[=:]\s*([^,;\n]+)', settings.get('label', ''))
    for clause in clauses:
        found = [key for key, pattern in ALIASES.items() if re.search(pattern, clause, re.I)]
        if 'macro_f1' in found and len(re.findall(r'f1', clause, re.I)) == 1:
            found = [key for key in found if key != 'f1']
        negative = re.search(r'보지\s*않|필수.*아니|불필요|제외|중요하지|않아도|사용하지|not\s+(?:required|important)|ignore|do not', clause, re.I)
        positive = re.search(r'중요|중점|집중|우선|성공|최소화|최대화|줄인|낮춘|높인|개선|평가한다|측정한다|focus|priorit|important|minimi|maximi', clause, re.I)
        if negative:
            rejected.update(found)
        elif positive:
            selected += found
            known = [name.strip() for name in classes if name.strip() and name.strip() in clause]
            focus += known
            # Common coordinated prose: "정상·병상 이탈 F1이 중요하다".
            match = re.search(r'([가-힣][가-힣 ·ㆍ,]*?)\s+(?:F1|Recall|Precision)', clause, re.I)
            if match and not known and re.search(r'[·ㆍ,]', match[1]):
                focus += [re.sub(r'^과\s*', '', part.strip()) for part in re.split(r'[·ㆍ,]', match[1]) if part.strip()]
    selected = list(dict.fromkeys(key for key in selected if key not in rejected))
    primary = canonical(settings.get('metric', ''))
    proposed = primary or next((key for key in selected if key not in {'f1', 'recall', 'precision'}), '')
    return {
        'metric': proposed, 'direction': settings.get('direction') or direction(proposed),
        'interest_metrics': ', '.join(key for key in selected if key not in {proposed, 'f1', 'recall', 'precision'}),
        'focus_classes': ', '.join(dict.fromkeys(focus)),
        'class_metrics': ', '.join(key for key in selected if key in {'f1', 'recall', 'precision'}),
        'message': '문맥에서 찾은 제안입니다. 주 지표·방향·클래스 이름을 확인하고 필요한 항목을 수정한 뒤 저장하세요. 모호한 표현은 자동 선택하지 않습니다.',
    }


def editor_fields(settings):
    controls = ''.join(
        f'<label>{label}<input name="{key}" value="{escape(settings.get(key, ""))}" '
        f'placeholder="{placeholder}"></label>'
        for key, label, placeholder in (
            ('interest_metrics', '추가 관심 지표 (쉼표 구분)', '예: rmse|minimize, accuracy|maximize'),
            ('focus_classes', '중점 클래스 (이름 또는 라벨 ID, 쉼표 구분)', '예: 정상, 병상 이탈'),
            ('class_metrics', '중점 클래스에서 볼 지표 (쉼표 구분)', '예: f1|maximize'),
        )
    )
    return f'<fieldset data-evaluation-editor style="grid-column:1 / -1;min-width:0;border:1px solid #dce6e3;border-radius:8px;padding:16px"><legend>평가 비교 표시 설정</legend><p>주 지표와 개선 방향은 위 설정을 사용합니다. 추가 지표는 지표명|방향으로 입력합니다. 미측정 항목은 미측정으로 표시됩니다.</p>{controls}<button type="button" class="secondary" data-evaluation-suggest>목표·성공 기준에서 평가 항목 제안</button><p role="status" data-evaluation-status>제안은 저장 전 확인·수정할 수 있습니다. 변경은 다음 회차부터 적용됩니다.</p></fieldset>'
