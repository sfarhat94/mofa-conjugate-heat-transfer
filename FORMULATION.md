# Mathematical formulation and discretization

## 1. Pore-scale conjugate heat problem

The domain $\hat\Omega$ is split into fluid $\hat B$ and solid $\hat G$, with fluid–solid interface $\hat\Gamma^{(1)}$. Hats denote dimensional quantities. With volumetric heat capacities $\hat C_i=\hat\rho_i\hat c_{p,i}$ and conductivities $\hat k_i$, $i\in\lbrace B,G\rbrace$, the energy equations are

$$
\hat C_B\frac{\partial \hat T_B}{\partial \hat t}+\hat\nabla\cdot\Big(\hat C_B\,\hat{\mathbf u}\,\hat T_B-\hat k_B\hat\nabla\hat T_B\Big)=0\quad\text{in }\hat B,
\qquad
\hat C_G\frac{\partial \hat T_G}{\partial \hat t}-\hat\nabla\cdot\Big(\hat k_G\hat\nabla\hat T_G\Big)=0\quad\text{in }\hat G .
$$

Advection acts only in the fluid, and $\hat{\mathbf u}$ is the steady velocity from the geometry and flow stage.

**Interface.** Let $\hat{\mathbf n}_B$ point out of the fluid and define the heat flux from fluid to solid as $\hat q_\Gamma=\hat{\mathbf n}_B\cdot(-\hat k_B\hat\nabla\hat T_B)$. Heat is conserved across the interface, and a linear contact law allows a temperature jump:

$$
\hat{\mathbf n}_B\cdot\big(-\hat k_B\hat\nabla\hat T_B\big)=-\,\hat{\mathbf n}_G\cdot\big(-\hat k_G\hat\nabla\hat T_G\big)=\hat q_\Gamma,
\qquad
\hat q_\Gamma=\hat h_\Gamma\big(\hat T_B-\hat T_G\big)\quad\text{on }\hat\Gamma^{(1)} .
$$

Here $\hat h_\Gamma>0$ is a constant interfacial conductance. Perfect contact is the limit $\hat h_\Gamma\to\infty$, where a bounded flux forces $\hat T_B=\hat T_G$. The law is instantaneous: it stores no heat at the interface.

**External boundaries.**

- **Inlet** $x=0$: the fluid temperature is prescribed, $\hat T_B=\hat T_{\rm ref}+\Delta\hat T_B\,f(\hat t)$. The solid portion is insulated (homogeneous Neumann).
- **Outlet** $x=L_x$: zero conductive flux in both phases. Heat still leaves the fluid by advection.
- **Transverse** $y=0,\ L_y$: periodic.

## 2. Averaging regions and phase-region states

The domain is covered by $N$ square averaging regions $Y^{(n)}$ of side $\hat\ell$, with

$$
\epsilon=\frac{\hat\ell}{\hat L},\qquad B^{(n)}=Y^{(n)}\cap B,\qquad G^{(n)}=Y^{(n)}\cap G .
$$

Every nonempty phase-region set carries one state, its intrinsic (phase-only) average:

$$
\overline T_B^{(n)}=\frac{1}{|B^{(n)}|}\int_{B^{(n)}}T_B\,d\mathbf x\quad(B^{(n)}\neq\varnothing),
\qquad
\overline T_G^{(n)}=\frac{1}{|G^{(n)}|}\int_{G^{(n)}}T_G\,d\mathbf x\quad(G^{(n)}\neq\varnothing).
$$

The states are collected in $\overline{\mathbf T}\in\mathbb R^{N_s}$: all fluid states first, then all solid states. Here $N_s=N_B+N_G$, where $N_B$ and $N_G$ count the regions containing fluid and solid; $N_s=2N$ when every region is mixed.

**Single-phase and mixed regions.** A region may contain only fluid, only solid, or both. A missing phase simply has no state, no average constraint and no residual, so every closure problem below remains square.

Within a region, either phase may also consist of several disconnected pieces; for example, $G^{(n)}$ is usually a set of separate grains. For a quantity transported only in the fluid, a disconnected fluid piece would be isolated, because the quantity cannot cross the solid. In conjugate heat transfer, heat flows through both phases and the phases are coupled at every interface, so no piece is thermally isolated. The steady conjugate operator is nonsingular when the coupled thermal domain communicates with a prescribed-temperature boundary and no component is thermally isolated.

Equivalently, the model is MoFA applied to the subdomains $\lbrace B^{(n)},G^{(n)}\rbrace$, with the fluid–solid interface acting as an internal, flux-conserving interface between subdomains.

**Small phase fractions.** Every nonempty phase-region intersection retains its own intrinsic average. The smallest phase fraction and the conditioning of the closure system are reported to identify potentially poorly resolved regions.

## 3. Dimensionless high-advection form

**Scales.** The fluid defines the reference scales; the solid keeps its own:

$$
\hat T_i=\hat T_{\rm ref}+\Delta\hat T_i\,T_i,\qquad
\hat k_i=\hat{\mathcal K}_i\,k_i,\qquad
\hat C_i=\hat{\mathcal C}_i\,C_i,\qquad i\in\lbrace B,G\rbrace,
$$

$$
\Lambda_K=\frac{\hat{\mathcal K}_G}{\hat{\mathcal K}_B},\qquad
\Lambda_C=\frac{\hat{\mathcal C}_G}{\hat{\mathcal C}_B},\qquad
\Theta_T=\frac{\Delta\hat T_G}{\Delta\hat T_B},\qquad
\hat D_B=\frac{\hat{\mathcal K}_B}{\hat{\mathcal C}_B},\qquad
\hat{\mathcal T}_{D}=\frac{\hat L^2}{\hat D_B}.
$$

Lengths are scaled by $\hat\ell$, velocity by $\widehat U=\max|\hat{\mathbf u}|$, and time by the enlarged observation scale $\hat t=\hat{\mathcal T}_D\,\omega^{-1}t$ with $0<\omega\le1$. The dimensionless groups are

$$
Pe=\frac{\widehat U\hat L}{\hat D_B},\qquad
\epsilon_0=\epsilon\,\omega,\qquad
Pe^{(s)}=\epsilon_0\,Pe,\qquad
Bi_{\Gamma,L}=\frac{\hat h_\Gamma\hat L}{\hat{\mathcal K}_B},\qquad
Bi_\Gamma=\frac{\hat h_\Gamma\hat\ell}{\hat{\mathcal K}_B}=\epsilon\,Bi_{\Gamma,L}.
$$

**Equations.** Define the phase flux operators

$$
\mathbf J_B(a)=Pe^{(s)}\,C_B\,\mathbf u_0\,a-\omega\,k_B\nabla a,
\qquad
\mathbf J_G(a)=-\,\omega\,\Lambda_K\Theta_T\,k_G\nabla a .
$$

Then the dimensionless energy equations are

$$
C_B\frac{\partial T_B}{\partial t}+\epsilon_0^{-2}\,\nabla\cdot\mathbf J_B(T_B)=0\ \ \text{in }B,
\qquad
\Lambda_C\Theta_T C_G\frac{\partial T_G}{\partial t}+\epsilon_0^{-2}\,\nabla\cdot\mathbf J_G(T_G)=0\ \ \text{in }G,
$$

with the contact law

$$
\mathbf n_B\cdot\mathbf J_B(T_B)=\omega\,Bi_\Gamma\big(T_B-\Theta_T T_G\big),
\qquad
\mathbf n_G\cdot\mathbf J_G(T_G)=-\,\omega\,Bi_\Gamma\big(T_B-\Theta_T T_G\big).
$$

$T_B-\Theta_T T_G$ is the physical temperature jump on the fluid scale. Perfect contact replaces the contact law by $T_B=\Theta_T T_G$ together with $\mathbf n_B\cdot\mathbf J_B+\mathbf n_G\cdot\mathbf J_G=0$. Setting $\omega=1$ recovers the original MoFA scaling.

**Choice of $\omega$.** The high-advection construction keeps the transport strength in the closure operator at order one. The problem is specified by a grain-scale Péclet number $Pe_{d_0}$, which sets the system value $Pe=(\hat{\mathcal L}/d_0)\,Pe_{d_0}$. Then

$$
\omega=\min\!\left(1,\ \frac{1}{\epsilon\,Pe_L}\right)
\quad\Longrightarrow\quad
Pe^{(s)}=1\quad\text{and}\quad \epsilon_0=\frac{1}{Pe_L}\ \ \text{whenever }\epsilon Pe_L>1 .
$$

**Grain-scale contact number.** The problem specifies the contact conductance through $Bi_{\Gamma,d_0}=\hat h_\Gamma d_0/\hat{\mathcal K}_B$, so that $Bi_{\Gamma,L}=(\hat L/d_0)\,Bi_{\Gamma,d_0}$ and $Bi_\Gamma=(\hat\ell/d_0)\,Bi_{\Gamma,d_0}$. The same physical $\hat h_\Gamma$ is then kept when the domain or the region size changes.

**Prescribed velocity.** The velocity is the fixed field from the geometry and flow stage, so $\mathbf u_\epsilon\equiv\mathbf u_0$ and every higher-order velocity correction vanishes ($\mathbf u_j=\mathbf 0$ for $j\ge1$). This removes all velocity-forced closure families of the general high-advection derivation.

## 4. Closure representation and the four retained closure problems

Two fast times, $\tau_1=\epsilon_0^{-1}t$ and $\tau_2=\epsilon_0^{-2}t$, and the expansion $T_i=T_{0,i}+\epsilon_0T_{1,i}+\epsilon_0^2T_{2,i}+\dots$ lead to a closure form for the pore-scale field. After the ordered problems are recombined, it reads in compact notation

$$
\mathbf T(\mathbf x,t)=\chi^{[1]}(\mathbf x)\,\overline{\mathbf T}(t)+\chi^{[3]}(\mathbf x)\,\mathbf f(t)
+\epsilon_0^{2}\Big(\chi^{[2]\lbrace1\rbrace}(\mathbf x)\,\frac{d\overline{\mathbf T}}{dt}+\chi^{[4]\lbrace1\rbrace}(\mathbf x)\,\frac{d\mathbf f}{dt}\Big)+O(\epsilon_0^{3}),
$$

where $\mathbf f=[f_B,0]^{\mathsf T}$ contains the fluid inlet signal and a zero solid entry retained for the array representation. Each column of $\chi^{[1]}$ and $\chi^{[2]\lbrace1\rbrace}$ is a pair of fields (fluid part, solid part) generated by one phase-region state; each column of $\chi^{[3]}$ and $\chi^{[4]\lbrace1\rbrace}$ is associated with one entry of the inlet vector; the solid-inlet columns are identically zero. Higher temporal families regroup beyond the retained accuracy and are dropped.

**Closure problems.** Write $\nabla\cdot\mathbf J$ for the conjugate operator ($\mathbf J_B$ in the fluid, $\mathbf J_G$ in the solid), and $M(\mathbf x)$ for the storage coefficient field ($C_B$ in $B$, $\Lambda_C\Theta_TC_G$ in $G$). An average condition cannot be imposed on a transport equation without an extra unknown. Following Pietrzyk (2025), each phase-region equation therefore receives a spatially uniform *closure residual* $\kappa$, solved for together with $\chi$. For each source $(s,k)$, meaning phase $s$ in region $k$:

$$
\begin{aligned}
&\text{Static average:}  &&\nabla\cdot\mathbf J\big(\chi^{[1]}_{sk}\big)=\kappa^{[1]}_{sk}, &&\big\langle\chi^{[1]}_{sk}\big\rangle_{i,n}=\delta_{is}\,\delta_{nk},\\
&\text{Dynamic average:} &&\nabla\cdot\mathbf J\big(\chi^{[2]\lbrace1\rbrace}_{sk}\big)+M\,\chi^{[1]}_{sk}=\kappa^{[2]\lbrace1\rbrace}_{sk}, &&\big\langle\chi^{[2]\lbrace1\rbrace}_{sk}\big\rangle_{i,n}=0,\\
&\text{Static boundary:} &&\nabla\cdot\mathbf J\big(\chi^{[3]}_{s}\big)=\kappa^{[3]}_{s}, &&\big\langle\chi^{[3]}_{s}\big\rangle_{i,n}=0,\\
&\text{Dynamic boundary:}&&\nabla\cdot\mathbf J\big(\chi^{[4]\lbrace1\rbrace}_{s}\big)+M\,\chi^{[3]}_{s}=\kappa^{[4]\lbrace1\rbrace}_{s}, &&\big\langle\chi^{[4]\lbrace1\rbrace}_{s}\big\rangle_{i,n}=0 .
\end{aligned}
$$

Here $\langle\cdot\rangle_{i,n}$ is the intrinsic average over phase $i$ in region $n$, and each $\kappa$ is constant on every phase-region set $B^{(n)}$, $G^{(n)}$.

**Boundary conditions shared by all four problems:**

- the homogeneous contact law of Section 3, or perfect contact;
- continuity of temperature and normal flux between neighbouring regions wherever the same phase exists on both sides;
- zero conductive flux at the outlet;
- periodicity in $y$.

**Inlet conditions** are homogeneous Dirichlet on the fluid and homogeneous Neumann on the solid, except that the fluid-driven static boundary closure has $\chi^{[3]}_B=1$ on the fluid inlet (the inlet shape is $f_1(\mathbf x)=1$).

Because all regions are solved simultaneously as one field on the whole domain, the inter-region matching conditions are satisfied automatically.

## 5. Reduced model and downscaling

**Model.** Averaging the ordered equations and recombining them, as in Pietrzyk (2025, SM-1), gives a balance of closure residuals. Since $\mathbf u_j=\mathbf 0$ for $j\ge1$, only the four families above contribute:

$$
\beta_1\frac{d\overline{\mathbf T}}{dt}+\beta_2\frac{d\mathbf f}{dt}+\beta_3\overline{\mathbf T}+\beta_4\mathbf f=O(\epsilon_0),
\qquad
\beta_1=\kappa^{[2]\lbrace1\rbrace},\quad
\beta_2=\kappa^{[4]\lbrace1\rbrace},\quad
\beta_3=\epsilon_0^{-2}\kappa^{[1]},\quad
\beta_4=\epsilon_0^{-2}\kappa^{[3]} .
$$

$\beta_1,\beta_3\in\mathbb R^{N_s\times N_s}$ and $\beta_2,\beta_4\in\mathbb R^{N_s\times2}$; the second column is zero because the solid inlet is insulated. The states are intrinsic averages, so no porosity factors appear. Dropping the remainder gives the ODE system that is integrated:

$$
\frac{d\overline{\mathbf T}}{dt}=-\beta_1^{-1}\Big(\beta_3\overline{\mathbf T}+\beta_2\frac{d\mathbf f}{dt}+\beta_4\mathbf f\Big).
$$

**Downscaling.** The pore-scale temperature at any saved time follows from the closure form:

$$
\mathbf T_D=\chi^{[1]}\overline{\mathbf T}+\chi^{[3]}\mathbf f+\epsilon_0^{2}\Big(\chi^{[2]\lbrace1\rbrace}\frac{d\overline{\mathbf T}}{dt}+\chi^{[4]\lbrace1\rbrace}\frac{d\mathbf f}{dt}\Big),
$$

and the dimensional temperatures are $\hat T_{D,i}=\hat T_{\rm ref}+\Delta\hat T_i\,T_{D,i}$. For plotting, the solid field is multiplied by $\Theta_T$ so that both phases are on the common scale $\Delta\hat T_B$.

**What the truncation neglects.** Substituting $\mathbf T_D$ into the pore-scale equation and using the four closure problems shows that every term collapses onto the residual space or the storage term:

$$
M\frac{\partial\mathbf T_D}{\partial t}+\epsilon_0^{-2}\nabla\cdot\mathbf J(\mathbf T_D)
=\mathcal Q\Big[\beta_1\dot{\overline{\mathbf T}}+\beta_2\dot{\mathbf f}+\beta_3\overline{\mathbf T}+\beta_4\mathbf f\Big]
+\epsilon_0^{2}\,M\Big(\chi^{[2]\lbrace1\rbrace}\ddot{\overline{\mathbf T}}+\chi^{[4]\lbrace1\rbrace}\ddot{\mathbf f}\Big),
$$

where $\mathcal Q$ spreads each entry of a state vector uniformly over its phase-region set. The bracket vanishes identically by the reduced model.

Two consequences follow:

- The downscaled field satisfies the pore-scale problem exactly, apart from the source $\epsilon_0^2M(\chi^{[2]\lbrace1\rbrace}\ddot{\overline{\mathbf T}}+\chi^{[4]\lbrace1\rbrace}\ddot{\mathbf f})$, and its phase-region averages equal $\overline{\mathbf T}$ exactly.
- For a prescribed velocity, the retained representation truncates the temporal hierarchy. Steady states are reproduced exactly, while rapidly varying forcing and phase averages make the omitted higher temporal terms more important.

## 6. Discrete implementation

**Grid.** The closure problems are solved on the same uniform grid as the flow, so they are discretized exactly like the DNS solver. All unknowns are cell-centred temperatures; averaging-region coordinates are used, so the cell size is $\Delta x/\hat\ell$.

**Conservative operator $A$** (`assemble_cht_operator`). For each face of each cell:

- **Same phase:** conduction with the harmonic-mean conductivity; in the fluid, first-order upwind advection using the discretely divergence-free face velocity.
- **Fluid–solid face:** the interface temperature is eliminated. Placing all temperatures on the common scale gives a face conductance

$$
H=\frac{1}{R_B+R_G+R_\Gamma},\qquad
R_B=\frac{h}{\omega k_B},\qquad
R_G=\frac{\Theta_T\,h}{\omega\Lambda_K\Theta_T k_G},\qquad
R_\Gamma=\begin{cases}0&\text{perfect contact}\\ \dfrac{\gamma}{\omega Bi_\Gamma}&\text{finite resistance}\end{cases}
$$

  where $h$ is the half-cell distance. The fluid-to-solid flux is $H(T_B-\Theta_TT_G)$. The factor $\gamma=|\Gamma^{(1)}|_{\rm staircase}/|\Gamma^{(1)}|_{\rm true}$ (about $4/\pi$ for discs) corrects the overestimated contact area of the staircase interface, so the total contact conductance equals the physical $\hat h_\Gamma|\hat\Gamma^{(1)}|$.
- **Inlet:** Fluid Dirichlet faces use a half-cell conduction distance and carry the inflow advective flux. These contributions form the first boundary column of $B$. Solid inlet faces have zero flux, so the second column is zero.
- **Outlet:** advective outflow only.

Every interior flux appears with opposite signs in the two cells that share the face, so the column sums of $A$ vanish away from the inlet and outlet. The code checks this as a discrete conservation test.

**Constrained solve.** Let $P$ compute the phase-region averages and let $Q$ place one uniform residual on every cell of a phase-region set, so that $PQ=I$. Each closure group is the saddle-point problem

$$
\begin{bmatrix}A&-Q\\ P&0\end{bmatrix}\begin{bmatrix}\chi\\ \kappa\end{bmatrix}=\begin{bmatrix}r\\ g\end{bmatrix},
$$

with the forcing $r$ and average target $g$ given in the table below.

| Group | Forcing $r$ | Target $g$ |
|---|---|---|
| $\chi^{[1]}$ | $0$ | $I$ |
| $\chi^{[2]\lbrace1\rbrace}$ | $-M\chi^{[1]}$ | $0$ |
| $\chi^{[3]}$ | $B$ | $0$ |
| $\chi^{[4]\lbrace1\rbrace}$ | $-M\chi^{[3]}$ | $0$ |

Since $P=V^{-1}Q^{\mathsf T}$, with $V$ the diagonal matrix of phase-region volumes in cell units, the system is solved exactly through the Schur complement after one sparse LU factorization of $A$:

$$
S=Q^{\mathsf T}A^{-1}Q,\qquad
\kappa=S^{-1}\big(Vg-Q^{\mathsf T}A^{-1}r\big),\qquad
\chi=A^{-1}\big(r+Q\kappa\big).
$$

No penalty or regularization is introduced; the average constraints hold to round-off.

**Downscaling by linearity.** $\chi^{[1]}\overline{\mathbf T}$ is a single constrained solve with target $g=\overline{\mathbf T}$. Likewise, $\chi^{[2]\lbrace1\rbrace}\dot{\overline{\mathbf T}}$ is a single solve with forcing $-M\chi^{[1]}\dot{\overline{\mathbf T}}$. Each snapshot therefore costs three solves instead of one per state.

**Time integration of the reduced model.** The reduced model is linear with constant coefficients, $\dot{\overline{\mathbf T}}=A_{\rm red}\overline{\mathbf T}+\mathbf g(t)$. It is integrated with fixed-step BDF2 (backward Euler for the first step):

$$
\Big(\tfrac32 I-\Delta t\,A_{\rm red}\Big)\overline{\mathbf T}^{\,n+1}=2\overline{\mathbf T}^{\,n}-\tfrac12\overline{\mathbf T}^{\,n-1}+\Delta t\,\mathbf g^{\,n+1}.
$$

This is the same scheme as the DNS solver, but applied to $N_s$ states instead of the full grid. Because $A_{\rm red}$ is constant, the two dense matrices are factorized once and every step costs only two triangular solves. Adaptive integrators instead refactorize whenever the step changes, which is expensive for sharp pulses and many states. The active raised-cosine pulse duration is resolved with `ode_steps_per_pulse` steps, and both the solution and its derivative $\dot{\overline{\mathbf T}}=A_{\rm red}\overline{\mathbf T}+\mathbf g$ (evaluated at the steps, as the scheme defines it) are interpolated linearly to the save times. The derivative is never recomputed from interpolated states: with stiff modes, that would amplify the interpolation error and spoil the downscaled field, although the averages themselves would be unaffected.

## 7. Raised-cosine inlet and boundary applicability

The fluid-inlet signal is

$$
f_{B,2}(t_D)=
\begin{cases}
\frac{1}{2}\left[1-\cos\left(2\pi t_D/T_{\mathrm{off},D}\right)\right],
  & 0\le t_D\le T_{\mathrm{off},D},\\
0, & t_D>T_{\mathrm{off},D}.
\end{cases}
$$

The first derivative is $\pi\sin(2\pi t_D/T_{\mathrm{off},D})/T_{\mathrm{off},D}$ during the active pulse, and zero after shutdown. Both the signal and its derivative vanish at the start and end of the pulse. The pulse duration is `inlet_duration_crossings` domain advective times; the inlet then stays at zero for a further `post_inlet_fraction` of that duration, up to `observation_crossings`. The forcing criterion $\Pi_B=\epsilon^2(C_B/k_B)\max|\mathrm d f_{B,2}/\mathrm d t_D|$ is evaluated using the exact maximum slope $\pi/T_{\mathrm{off},D}$.
