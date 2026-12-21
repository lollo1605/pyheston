.. raw:: html

   <div class="prename">{{ module }}.</div>
   <div class="empty"></div>

{{ name }}
{{ underline }}

.. currentmodule:: {{ module }}

.. autoclass:: {{ objname }}

  {% set selected = api_methods.get(fullname, []) %}
  {% if selected %}
  .. autosummary::
    :toctree:

  {% for item in selected %}
    ~{{ objname }}.{{ item }}
  {% endfor %}

  {% endif %}
  
  {% set selected_attrs = api_attributes.get(fullname, []) %}
  {% if selected_attrs %}
  .. autosummary::
    :toctree:

  {% for item in selected_attrs %}
    ~{{ objname }}.{{ item }}
  {% endfor %}

  {% endif %}
