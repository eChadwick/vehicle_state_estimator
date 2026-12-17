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