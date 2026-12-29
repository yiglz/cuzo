# cuzo: a 2D quasi-static field solver for PCB transmission-line cross-sections.
# Copyright (C) 2026  Yiğit Gölebatmaz
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""cuzo: 2D quasi-static field solver for PCB transmission-line cross-sections.

Public API: `analyze`, `synthesize`, `sweep` and `field_map`; `check_input`, warnings about the inputs without an
analysis; `copper_conductivity`, copper's conductivity by temperature.
"""

__version__ = "1.5.0"

from cuzo.api import analyze  # noqa: E402  (needs __version__ defined first)
from cuzo.copper import copper_conductivity  # noqa: E402
from cuzo.field import field_map  # noqa: E402
from cuzo.input_check import check_input  # noqa: E402
from cuzo.synth.root import synthesize  # noqa: E402
from cuzo.synth.sweep import sweep  # noqa: E402

__all__ = ["__version__", "analyze", "synthesize", "sweep", "field_map", "check_input", "copper_conductivity"]
