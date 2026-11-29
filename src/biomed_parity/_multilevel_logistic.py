"""Laplace likelihood and covariance for logistic mixed-effect models."""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit


@dataclass(frozen=True)
class _LaplaceMixedLogistic:
    x: np.ndarray
    z: np.ndarray
    y: np.ndarray
    groups: np.ndarray
    starts: np.ndarray

    def grouped(self, values):
        return np.add.reduceat(values, self.starts, axis=0)

    def _conditional(self, linear, random, u):
        eta = linear + np.einsum("ij,ij->i", random, u[self.groups])
        return eta, self.grouped(np.logaddexp(0, (1 - 2 * self.y) * eta)) + 0.5 * np.sum(u**2, axis=1)

    def mode(self, linear, random):
        dimension = self.z.shape[1]
        identity = np.eye(dimension)
        outer = random[:, :, None] * random[:, None, :]
        u = np.zeros((len(self.starts), dimension))
        for _ in range(70):
            eta, loss = self._conditional(linear, random, u)
            probability = expit(eta)
            weight = probability * expit(-eta)
            residual = np.where(self.y == 1, -expit(-eta), probability)
            gradient = u + self.grouped(random * residual[:, None])
            hessian = identity + self.grouped(weight[:, None, None] * outer)
            stable = (np.abs(gradient) <= 2e-11 * (1 + np.abs(u))).all(axis=1)
            if stable.all():
                return u, probability, weight, residual, hessian, loss
            step = np.linalg.solve(hessian, gradient[..., None])[..., 0]
            step[stable] = 0
            for _ in range(30):
                candidate = u - step
                _, updated = self._conditional(linear, random, candidate)
                acceptable = updated <= loss + 1e-14 * (1 + loss)
                if acceptable.all():
                    u = candidate
                    break
                step[~acceptable] /= 2
            else:
                raise ArithmeticError("logistic mixed-model conditional line search failed")
        raise ArithmeticError("logistic mixed-model conditional modes did not converge")

    def objective(self, parameters):
        n_fixed = self.x.shape[1]
        a, b = np.tril_indices(self.z.shape[1])
        factor = np.zeros((self.z.shape[1], self.z.shape[1]))
        factor[a, b] = parameters[n_fixed:]
        random = np.einsum("ij,jk->ik", self.z, factor)
        linear = np.einsum("ij,j->i", self.x, parameters[:n_fixed])
        u, probability, weight, residual, hessian, loss = self.mode(linear, random)
        value = loss.sum() + 0.5 * np.linalg.slogdet(hessian)[1].sum()

        # Differentiate the conditional mode and the log determinant. Holding
        # the mode fixed would omit part of the Laplace likelihood gradient.
        change_random = self.z[:, a]
        partial = np.column_stack((self.x, change_random * u[self.groups][:, b]))
        coupling = self.grouped((weight[:, None] * random)[:, :, None] * partial[:, None, :])
        coupling[:, b, n_fixed + np.arange(len(a))] += self.grouped(residual[:, None] * change_random)
        inverse = np.linalg.inv(hessian)
        mode_derivative = -(inverse @ coupling)[self.groups]
        eta_derivative = partial + np.einsum("ij,ijk->ik", random, mode_derivative)
        solved_random = np.einsum("ijk,ik->ij", inverse[self.groups], random)
        curvature = 0.5 * weight * (1 - 2 * probability) * np.einsum("ij,ij->i", random, solved_random)
        gradient = np.einsum("ij,i->j", partial, residual) + np.einsum("ij,i->j", eta_derivative, curvature)
        gradient[n_fixed:] += (weight[:, None] * change_random * solved_random[:, b]).sum(axis=0)
        return value, gradient

    def fixed_covariance(self, parameters, random, weights, hessian, *, singular):
        n_fixed = self.x.shape[1]
        if not singular:
            curvature = np.empty((len(parameters), len(parameters)))
            for column, value in enumerate(parameters):
                step = np.cbrt(np.finfo(float).eps) * max(1, abs(value))
                lower, upper = parameters.copy(), parameters.copy()
                lower[column] -= step
                upper[column] += step
                curvature[:, column] = (self.objective(upper)[1] - self.objective(lower)[1]) / (2 * step)
            curvature = (curvature + curvature.T) / 2
            try:
                np.linalg.cholesky(curvature)
                return np.linalg.inv(curvature)[:n_fixed, :n_fixed]
            except np.linalg.LinAlgError:
                pass
        # The profiled conditional Fisher information remains well defined
        # on the covariance boundary where the joint Hessian is unreliable.
        weighted = weights[:, None] * self.x
        coupling = self.grouped(random[:, :, None] * weighted[:, None, :])
        projected = np.linalg.solve(hessian, coupling)
        information = np.einsum("ij,ik->jk", self.x, weighted) - np.einsum("gij,gik->jk", coupling, projected)
        return np.linalg.inv(information)
