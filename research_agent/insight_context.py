"""Lossless researcher context, separate from the one request selected to execute."""
VERSION = 1


def context_for_record(record):
    saved = record.get('insight_context') or {}
    interpretation = record.get('interpretation') or {}
    original = record.get('raw_text') or saved.get('original_text') or record.get('user_insight') or record.get('request_text') or ''
    selected = saved.get('selected_request') or interpretation.get('request_text') or record.get('request_text') or original
    return {'version':VERSION,'original_text':original,'selected_request':selected,
            'selected_axis':record.get('axis') or record.get('active_axis'),
            'request_index':record.get('request_index',1),'request_count':record.get('request_count',1),
            'deferred_requests':saved.get('deferred_requests') or [],
            'policy':'Use the entire original text to understand rationale, relationships and fixed constraints. Execute only the selected request/axis in this trial; other requests are context or deferred, not permission for extra changes. If required inputs are missing or forbidden by the data contract, report the prerequisite instead of silently substituting an unrelated method.'}


def prompt_context(record):
    context=context_for_record(record)
    return '\n'.join(['Full original researcher insight (preserved; use as context):',context['original_text'],
                      'Selected action for this trial:',context['selected_request'],context['policy']])
