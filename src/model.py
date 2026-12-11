
import math
import torch
import torch.nn as nn


class FourierPINN(nn.Module):
    """
    Physics-Informed Neural Network with natural-frequency-based
    Fourier feature encoding.

    Architecture
    ------------
    The network uses a Fourier feature mapping to transform the temporal
    input into a representation containing normalised time and periodic
    components derived from the structural natural frequencies.

    Given the input time t, the feature mapping is defined as:

        gamma(t) = [t / T, sin(2*pi*f_i*t), cos(2*pi*f_i*t)]

    where:
        T   : Total simulation duration.
        f_i : i-th natural frequency of the structural system.

    The encoded features are processed by a fully connected neural
    network with Tanh activation functions. The network produces
    two displacement components corresponding to the two structural
    degrees of freedom.

    Output Scaling
    --------------
    The network output is multiplied by a characteristic displacement
    scale:

        u_scale = a_ref / omega_1^2

    where:
        a_ref   : Reference acceleration magnitude.
        omega_1 : First natural angular frequency.

    This scaling provides a characteristic displacement magnitude
    based on the acceleration and frequency scales of the system.

    Parameters
    ----------
    f_nat : list[float] or tuple[float, ...]
        Natural frequencies of the structural system in Hz.
        Each frequency contributes one sine and one cosine feature.
    duration : float
        Total simulation duration, used to normalise the temporal input.
    a_ref : float
        Reference acceleration magnitude used to determine the
        characteristic displacement scale.
    hidden_layers : int, optional
        Number of hidden fully connected layers. Defaults to 4.
    hidden_units : int, optional
        Number of neurons per hidden layer. Defaults to 64.

    Attributes
    ----------
    duration : float
        Simulation duration used for temporal normalisation.
    a_ref : float
        Reference acceleration magnitude.
    f_nat : torch.Tensor
        Natural frequencies stored as a model buffer.
    u_scale : float
        Characteristic displacement output scale.
    net : nn.Sequential
        Fully connected neural network with Tanh hidden activations.

    Notes
    -----
    The natural frequencies are used as predefined Fourier feature
    frequencies rather than learned frequency parameters.

    Registering f_nat as a buffer ensures that it is included in the
    model state and follows the model's device transformations without
    being treated as a trainable parameter.
    """

    def __init__(
        self,
        f_nat: list[float] | tuple[float, ...],
        duration: float,
        a_ref: float,
        hidden_layers: int = 4,
        hidden_units: int = 64,
    ):
        super().__init__()
        self.duration = float(duration)
        self.a_ref = float(a_ref)

        # Store the structural natural frequencies as a non-trainable
        # buffer so they are included in the model state and automatically
        # transferred when the model is moved between devices.
        f_tensor = torch.tensor(f_nat, dtype=torch.float32)
        self.register_buffer("f_nat", f_tensor)

        # Convert the first natural frequency from Hz to angular frequency.
        # The characteristic displacement scale follows from the
        # harmonic-oscillator relationship a = omega^2 * u.
        omega1 = 2.0 * math.pi * float(f_nat[0])
        self.u_scale = self.a_ref / (omega1 ** 2)

        # Each natural frequency contributes a sine-cosine feature pair.
        # An additional normalised temporal feature preserves information
        # about the overall position within the simulation interval.
        in_dim = 1 + 2 * len(f_nat)

        layers: list[nn.Module] = []
        prev_dim = in_dim

        # Construct the fully connected hidden layers.
        # Xavier uniform initialisation is used to control the initial
        # variance of activations across successive network layers.
        for _ in range(hidden_layers):
            linear = nn.Linear(prev_dim, hidden_units)
            nn.init.xavier_uniform_(linear.weight)
            nn.init.zeros_(linear.bias)

            layers.append(linear)
            layers.append(nn.Tanh())
            prev_dim = hidden_units

        # Map the final hidden representation to the two displacement
        # components associated with the structural degrees of freedom.
        out_layer = nn.Linear(prev_dim, 2)
        nn.init.xavier_uniform_(out_layer.weight)
        nn.init.zeros_(out_layer.bias)
        layers.append(out_layer)

        self.net = nn.Sequential(*layers)

    def encode_features(self, t: torch.Tensor) -> torch.Tensor:
        """
        Transform temporal coordinates into natural-frequency-based
        Fourier features.

        Feature formulation
        -------------------
        The encoded representation is:

            gamma(t) = [t_norm, sin(2*pi*f_i*t), cos(2*pi*f_i*t)]

            t_norm = t / duration

        The sine and cosine components represent periodic temporal
        patterns associated with the structural natural frequencies.

        Parameters
        ----------
        t : torch.Tensor
            Temporal coordinates with shape (N, 1), where N is the
            number of input time samples.

        Returns
        -------
        torch.Tensor
            Encoded temporal features with shape (N, 1 + 2*n_freq),
            where n_freq is the number of natural frequencies.
        """

        # Normalise time using the total simulation duration.
        # This provides a dimensionless feature representing the
        # relative temporal position within the observation interval.
        t_norm = t / self.duration

        # Generate periodic features using the structural natural
        # frequencies. Frequencies are expressed in Hz, so multiplying
        # by 2*pi converts them into angular phase rates.
        angles = 2.0 * math.pi * t * self.f_nat.view(1, -1)

        # Concatenate the temporal and periodic representations.
        return torch.cat([t_norm, torch.sin(angles), torch.cos(angles)], dim=1)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """
        Predict structural displacements from temporal coordinates.

        The temporal input is first transformed into Fourier features,
        which are then processed by the fully connected network.

        The raw network output is multiplied by the characteristic
        displacement scale to obtain displacement estimates in
        physical units.

        Parameters
        ----------
        t : torch.Tensor
            Temporal coordinates with shape (N, 1).

        Returns
        -------
        torch.Tensor
            Predicted structural displacements with shape (N, 2),
            corresponding to the two degrees of freedom.
        """

        # Encode the temporal input before passing it through the network.
        feats = self.encode_features(t)

        # Convert the network output into displacement estimates using
        # the characteristic physical scaling factor.
        return self.net(feats) * self.u_scale
