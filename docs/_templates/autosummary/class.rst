
.. raw:: html

   <div class="prename">{{ module }}.</div>
   <div class="empty"></div>

{{ name }}
{{ underline }}

.. currentmodule:: {{ module }}

.. autoclass:: {{ objname }}

{% set selected = api_methods.get(fullname, []) %}
{% set owners = method_owners.get(fullname, {}) %}

{% set own = [] %}
{% set inherited = [] %}

{% for item in selected %}
{% if owners[item] == fullname %}
{% set _ = own.append(item) %}
{% else %}
{% set _ = inherited.append(item) %}
{% endif %}
{% endfor %}

{% if own %}
.. rubric:: Methods

.. autosummary::
   :toctree: {{ objname }}

{% for item in own %}
   ~{{ fullname }}.{{ item }}
{% endfor %}
{% endif %}

{% if inherited %}
.. rubric:: Inherited methods

.. autosummary::

{% for item in inherited %}
   ~{{ owners[item] }}.{{ item }}
{% endfor %}
{% endif %}

