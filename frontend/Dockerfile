# Multi-stage build: stage 1 compiles the app with Node, stage 2 ships only the static files with nginx

# Step 1: build the React app into static files
FROM node:22-alpine AS build
WORKDIR /app
# Package files first, so npm ci stays cached until dependencies change
COPY package.json package-lock.json ./
# Clean install of the exact versions in package-lock.json
RUN npm ci
COPY . .
# vite build: optimized HTML/JS/CSS in /app/dist
RUN npm run build

# Step 2: serve the files with nginx, and forward /api calls to the api container
FROM nginx:1.27-alpine
# Our server config replaces nginx's default site
COPY nginx.conf /etc/nginx/conf.d/default.conf
# Only dist comes from stage 1; Node and node_modules are left behind (small image)
COPY --from=build /app/dist /usr/share/nginx/html
