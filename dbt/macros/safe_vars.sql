{# Safe dbt variable helpers: whitelist caller-provided run variables. #}

{% macro safe_as_of_date(var_name='as_of_date', default_value='2025-10-02 11:00:00') %}
  {% set value = var(var_name, default_value)|string %}
  {% if not modules.re.fullmatch('[0-9]{4}-[0-9]{2}-[0-9]{2}( [0-9]{2}:[0-9]{2}:[0-9]{2})?', value) %}
    {{ exceptions.raise_compiler_error("Unsafe as_of_date value: " ~ value) }}
  {% endif %}
  {{ return(value) }}
{% endmacro %}

{% macro safe_horizon_days(var_name='horizon_days', default_value=90, max_days=365) %}
  {% set raw = var(var_name, default_value)|string %}
  {% if not modules.re.fullmatch('[0-9]{1,3}', raw) %}
    {{ exceptions.raise_compiler_error("Unsafe horizon_days value: " ~ raw) }}
  {% endif %}
  {% set value = raw|int %}
  {% if value < 1 or value > max_days %}
    {{ exceptions.raise_compiler_error("horizon_days out of range: " ~ raw) }}
  {% endif %}
  {{ return(value) }}
{% endmacro %}
