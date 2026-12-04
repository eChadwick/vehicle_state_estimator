#pragma once

#include <Eigen/Dense>  // IWYU pragma: keep
#include <cassert>
#include <stdexcept>

#include "KalmanFilterBase.hpp"

template <typename ScalarType, int StateDimension>
class LinearKalmanFilter : public KalmanFilterBase<LinearKalmanFilter<ScalarType, StateDimension>,
                                                   ScalarType, StateDimension> {
  public:
    using Base = KalmanFilterBase<LinearKalmanFilter<ScalarType, StateDimension>, ScalarType,
                                  StateDimension>;
    using typename Base::StateSpaceMatrix;
    using typename Base::StateSpaceVector;

    LinearKalmanFilter(const StateSpaceVector& stateVector,
                       const StateSpaceMatrix& transitionMatrix,
                       const StateSpaceMatrix& errorCovarianceMatrix,
                       const StateSpaceMatrix& processNoiseMatrix)
        : Base(stateVector, errorCovarianceMatrix, processNoiseMatrix) {
        InitTransitionMatrix(transitionMatrix);
    }

    void Predict() {
        this->mStateVector = mTransitionMatrix * this->mStateVector;
        this->mErrorCovarianceMatrix =
            mTransitionMatrix * this->mErrorCovarianceMatrix * mTransitionMatrix.transpose() +
            this->mProcessNoiseMatrix;
    }

    template <int SensorDimension>
    void Update(
        const Eigen::Matrix<ScalarType, SensorDimension, 1>& sensorReading,
        const Eigen::Matrix<ScalarType, SensorDimension, SensorDimension>& sensorErrorCovariance,
        const Eigen::Matrix<ScalarType, SensorDimension, StateDimension>& measurementMatrix) {
        // 1. Innovation: y = z - H * x
        const Eigen::Matrix<ScalarType, SensorDimension, 1> z = sensorReading;
        const Eigen::Matrix<ScalarType, SensorDimension, 1> innovation =
            z - measurementMatrix * this->mStateVector;

        // 2. Innovation covariance: S = H * P * H^T + R
        const Eigen::Matrix<ScalarType, SensorDimension, StateDimension> hp =
            measurementMatrix * this->mErrorCovarianceMatrix;
        const Eigen::Matrix<ScalarType, SensorDimension, SensorDimension> innovationCov =
            hp * measurementMatrix.transpose() + sensorErrorCovariance;

        // 3. Kalman gain: K = P * H^T * S^{-1} (solved via LDLT without explicit inverse)
        const Eigen::LDLT<Eigen::Matrix<ScalarType, SensorDimension, SensorDimension>> ldlt(
            innovationCov);
        const Eigen::Matrix<ScalarType, StateDimension, SensorDimension> kalmanGain =
            ldlt.solve(measurementMatrix * this->mErrorCovarianceMatrix.transpose()).transpose();

        // 4. State update: x = x + K * y
        this->mStateVector += kalmanGain * innovation;

        // 5. Covariance update (Joseph form): P = (I - K * H) * P * (I - K * H)^T + K * R * K^T
        const Eigen::Matrix<ScalarType, StateDimension, StateDimension> iMinusKh =
            StateSpaceMatrix::Identity() - kalmanGain * measurementMatrix;
        this->mErrorCovarianceMatrix =
            iMinusKh * this->mErrorCovarianceMatrix * iMinusKh.transpose() +
            kalmanGain * sensorErrorCovariance * kalmanGain.transpose();
    }

    const StateSpaceMatrix& GetTransitionMatrix() const { return mTransitionMatrix; }

  private:
    void InitTransitionMatrix(const StateSpaceMatrix& transitionMatrix) {
        if (!transitionMatrix.allFinite()) {
            throw std::invalid_argument(KalmanFilterErrors::NonFiniteTransitionMatrix);
        }

        mTransitionMatrix = transitionMatrix;
    }

    StateSpaceMatrix mTransitionMatrix;
};